# -*- coding: utf-8 -*-
"""
Accepts a temperature series and collects chemical compositions from aMelts
output file Liquid_comp_tbl.txt. Computes liquid viscosity from Shaw, Hui,
Sehlke and the average of all three. Returns four pd.Series of liquid
viscosities.

Optionally combines these with a glass fraction with either the composition of
the bulk sample inferred from aMelts_ID or from a separate bulk sample
composition defined in p02_data/raw/regolith_data/regolith_comp.xlsx.

Inputs
------
    aMelts_ID: str
        Experimental ID for aMelts output.

    T_C: series or list
        Temperature space for which values are to be determined.

    sample: str | None
        Sample ID for glass composition. If None and glass_wt_pct > 0, the
        sample is inferred from aMelts_ID by removing the final underscore suffix.

    glass_wt_pct: float | None
        Constant wt% glass to mix with the aMelts liquid fraction.

Outputs
-------
    dict[str, pd.Series]
        {
            "l_visc_shaw": pd.Series,
            "l_visc_sehlke": pd.Series,
            "l_visc_hui": pd.Series,
            "l_visc_average": pd.Series,
        }

Notes
-----
    - aMelts liquid composition is read from:
          p02_data/raw/aMelts/<aMelts_ID>/output/Liquid_comp_tbl.txt
    - aMelts liquid mass is assumed to be wt% of the original bulk sample and is
      used directly for mixing with the optional glass wt%.
    - Glass composition is read as bulk oxide wt% from regolith_comp.xlsx.
    - Mixing is carried out in oxide wt% space, then converted to mol% before
      passing to the viscosity models.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from p03_io.sample_ox_comp_dict import sample_ox_comp_to_dict
from p04_preprocessing.mol_wt_vol_conversions_ox import wt_to_mol
from p05_models.visc_liq_hui import visc_hui
from p05_models.visc_liq_sehlke import visc_sehlke
from p05_models.visc_liq_shaw import visc_shaw


# Constants
# ---------
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
AMELTS_DIR = PROJECT_ROOT / "p02_data" / "raw" / "aMelts"

META_COLS = {"index", "Pressure", "Temperature", "mass"}


# Orchestrator
# ------------
def get_l_viscs(
    aMelts_ID: str,
    T_C,
    sample: str | None = None,
    glass_wt_pct: float | None = 0.0,
):
    """
    Return liquid viscosity predictions for the requested temperature series.

    Inputs
    ------
        aMelts_ID: str
            Experimental ID for aMelts output.

        T_C: array-like
            Target temperatures in degrees C.

        sample: str | None
            Sample ID for optional glass composition.  Must be provided if
            glass_wt_pct > 0

        glass_wt_pct: float | None
            Constant wt% glass to add to the liquid fraction.

    Output
    ------
        dict[str, pd.Series]
            Dectionary of pd.series of each viscosity series indexed by T_C.
    """

    T_C = _clean_temperature_input(T_C)
    liquid_df = _read_liquid_comp_tbl(aMelts_ID)
    liquid_interp_df = _interp_liquid_df(liquid_df, T_C)

    if glass_wt_pct is None:
        glass_wt_pct = 0.0
    
    if glass_wt_pct < 0:
        raise ValueError("glass_wt_pct must be >= 0.")
    
    if glass_wt_pct > 0:
        if sample is None:
            raise ValueError(
                "sample must be provided when glass_wt_pct > 0"
            )
    
        glass_wt_comp = _get_glass_wt_comp(sample)
    
        mix_df = _mix_liquid_with_glass(
            liquid_interp_df=liquid_interp_df,
            glass_wt_comp=glass_wt_comp,
            glass_wt_pct=glass_wt_pct,
        )
    else:
        mix_df = liquid_interp_df.copy()

    comp_molfrac_df = _comp_only_df_to_mol(mix_df)
    
    valid_rows = comp_molfrac_df.notna().any(axis=1)
    
    l_visc_shaw = pd.Series(np.nan, index=T_C, name="l_visc_shaw")
    l_visc_sehlke = pd.Series(np.nan, index=T_C, name="l_visc_sehlke")
    l_visc_hui = pd.Series(np.nan, index=T_C, name="l_visc_hui")
    
    if valid_rows.any():
        T_valid = T_C[valid_rows]
        comp_valid = comp_molfrac_df.loc[valid_rows]
    
        l_visc_shaw.loc[T_valid] = visc_shaw(comp_valid, T_valid)
        l_visc_sehlke.loc[T_valid] = visc_sehlke(comp_valid, T_valid)
        l_visc_hui.loc[T_valid] = visc_hui(comp_valid, T_valid)
    
    l_visc_average = pd.concat(
        [l_visc_shaw, l_visc_sehlke, l_visc_hui],
        axis=1,
    ).mean(axis=1)
    l_visc_average.name = "l_visc_average"

    return {
        "l_visc_shaw": l_visc_shaw,
        "l_visc_sehlke": l_visc_sehlke,
        "l_visc_hui": l_visc_hui,
        "l_visc_average": l_visc_average,
    }


# Helpers
# -------
def _clean_temperature_input(T_C) -> np.ndarray:
    """Return 1D float ndarray of temperatures."""
    T_C = np.asarray(T_C, dtype=float)

    if T_C.ndim == 0:
        T_C = T_C.reshape(1)

    if T_C.ndim != 1:
        raise ValueError("T_C must be a 1D series, list or ndarray.")

    return T_C


def _liquid_comp_path(aMelts_ID: str) -> Path:
    """Return path to aMelts Liquid_comp_tbl.txt for one experiment."""
    folder = AMELTS_DIR / str(aMelts_ID) / "output"

    candidates = [
        folder / "Liquid_comp_tbl.txt",
        folder / "liquid_comp_tbl.txt",
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Could not find Liquid_comp_tbl.txt for aMelts_ID '{aMelts_ID}' in {folder}"
    )


def _read_liquid_comp_tbl(aMelts_ID: str) -> pd.DataFrame:
    """Read aMelts Liquid_comp_tbl.txt into a dataframe."""
    path = _liquid_comp_path(aMelts_ID)

    df = pd.read_csv(
        path,
        sep=r"\s+",
        skiprows=3,
    )

    if df.empty:
        raise RuntimeError(f"No data found in {path}")

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Temperature" not in df.columns:
        raise RuntimeError(f"Temperature column not found in {path}")

    if "mass" not in df.columns:
        raise RuntimeError(f"mass column not found in {path}")

    # Drop rows where there is no liquid
    df = df.dropna(subset=["Temperature", "SiO2"])
    df = df[df["mass"] > 0].copy()

    if df.empty:
        raise RuntimeError(f"No liquid-bearing rows found in {path}")

    df = df.sort_values("Temperature").drop_duplicates("Temperature", keep="last")
    df = df.reset_index(drop=True)

    return df


def _interp_liquid_df(liquid_df: pd.DataFrame, T_C) -> pd.DataFrame:
    """
    Interpolate all numeric liquid columns onto the requested temperature grid.
    """
    T_C = _clean_temperature_input(T_C)
    source_T = liquid_df["Temperature"].to_numpy(dtype=float)

    out = pd.DataFrame(index=T_C)
    out.index.name = "Temperature"

    numeric_cols = [
        col for col in liquid_df.columns
        if pd.api.types.is_numeric_dtype(liquid_df[col])
    ]

    for col in numeric_cols:
        y = liquid_df[col].to_numpy(dtype=float)

        if len(source_T) < 2:
            vals = np.full_like(T_C, np.nan, dtype=float)
        else:
            vals = np.interp(T_C, source_T, y, left=np.nan, right=np.nan)
            vals[T_C < source_T.min()] = np.nan
            vals[T_C > source_T.max()] = np.nan

        out[col] = vals

    if out.isna().all(axis=None):
        raise RuntimeError("All interpolated liquid values are NaN.")

    return out


def _get_glass_wt_comp(sample: str) -> dict[str, float]:
    """
    Read one sample bulk oxide composition from regolith_comp.xlsx as wt%.
    """
    glass_wt_comp = sample_ox_comp_to_dict(
        sample=sample,
        fe_mode="auto_fe",
        normalise=True,
    )

    return glass_wt_comp


def _mix_liquid_with_glass(
    liquid_interp_df: pd.DataFrame,
    glass_wt_comp: dict[str, float],
    glass_wt_pct: float,
) -> pd.DataFrame:
    """
    Mix interpolated aMelts liquid composition with a constant glass fraction.

    Mixing is performed in oxide wt% using the aMelts liquid mass and the
    user-specified glass_wt_pct. The mixed composition remains in wt%.
    """
    liquid_interp_df = liquid_interp_df.copy()
    comp_cols = [c for c in liquid_interp_df.columns if c not in META_COLS]

    for ox in glass_wt_comp:
        if ox not in liquid_interp_df.columns:
            liquid_interp_df[ox] = 0.0
            comp_cols.append(ox)

    comp_cols = sorted(set(comp_cols))

    comp_df = liquid_interp_df[comp_cols].copy().fillna(0.0)
    liquid_mass = liquid_interp_df["mass"].astype(float)

    glass_series = pd.Series(glass_wt_comp, dtype=float).reindex(
        comp_cols,
        fill_value=0.0,
    )

    mixed_rows = []

    for idx, row in comp_df.iterrows():
        liq_series = row.astype(float).reindex(comp_cols, fill_value=0.0)
        liq_total = liq_series.sum()

        if liq_total <= 0:
            mixed = glass_series.copy()
        else:
            liq_wt_pct = liq_series / liq_total * 100.0

            mixed_mass = (
                liq_wt_pct * liquid_mass.loc[idx]
                + glass_series * glass_wt_pct
            )

            mixed = mixed_mass / mixed_mass.sum() * 100.0

        mixed_rows.append(mixed)

    mixed_df = pd.DataFrame(mixed_rows, index=liquid_interp_df.index)

    out = liquid_interp_df.copy()
    out[comp_cols] = mixed_df[comp_cols]

    return out


def _comp_only_df_to_mol(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return composition-only dataframe in oxide mol% for viscosity models.

    Input composition is assumed to be oxide wt%.

    Rows with no valid composition are returned as NaN rows, so that
    viscosities can later be masked or skipped rather than crashing.
    """
    comp_cols = [c for c in df.columns if c not in META_COLS]

    mol_rows = []
    row_index = []

    for idx, row in df[comp_cols].iterrows():
        wt_dict = row.dropna().to_dict()

        if len(wt_dict) == 0:
            mol_rows.append({})
        else:
            mol_rows.append(wt_to_mol(wt_dict))

        row_index.append(idx)

    comp_df = pd.DataFrame(mol_rows, index=row_index)
    comp_df.index = comp_df.index.astype(float)

    return comp_df


# Main as test
# ------------
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    T_C = np.arange(900, 1400, 10)
    
    aMelts_ID = "TUBS-Sch_IW"

    l_viscs = get_l_viscs(
        aMelts_ID=aMelts_ID,
        T_C=T_C,
        sample=None,
        glass_wt_pct=0.0,
    )

    # Print head (keep your existing debug)
    for key, val in l_viscs.items():
        print()
        print(key)
        print(val.head())

    # -----------------
    # Plot viscosities
    # -----------------
    fig, ax = plt.subplots()

    for key, series in l_viscs.items():
        ax.plot(series.index, series.values, marker="o", label=key)

    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("log10(viscosity / Pa·s)")
    ax.set_title(f"l_visc {aMelts_ID}")
    ax.set_xlim(950, 1400)
    ax.set_ylim(0,8)

    ax.legend()
    ax.grid(True)

    plt.show()
        
    
        
        