# -*- coding: utf-8 -*-
"""
Liquid viscosity from Hui parameters for anhydrous silicate liquids.

Allows either:
    1. Fixed composition for all temperatures
       - mol_pct as dict or pd.Series

    2. Temperature-varying composition
       - mol_pct as pd.DataFrame with index = T_C and columns = oxides

Returns
-------
    log10(viscosity / Pa.s)

Inputs
------
    mol_pct:
        dict or pd.Series:
            Fixed oxide composition in mol%

        pd.DataFrame:
            Temperature-varying oxide composition in mol%
            Index = T_C
            Columns = oxide names

    T_C:
        float or ndarray
            Temperature in degrees C

Outputs
-------
    float or pd.Series
        log10(viscosity / Pa.s)

Notes
-----
    - Anhydrous version only
    - Input composition is regrouped to Hui components internally
    - Scalar T_C gives float output
    - Array-like T_C gives pd.Series output indexed by temperature
"""

# Libraries
# ---------
import numpy as np
import pandas as pd
from pathlib import Path


# Constants
# ---------
HERE = Path(__file__).resolve().parent
HUI_PARAMS_DF = pd.read_csv(HERE / "visc_liq_hui_params.csv", index_col=0)


# Orchestrator
# ------------
def visc_hui(mol_pct, T_C):
    """
    Calculate liquid viscosity from Hui parameters.

    Inputs
    ------
        dict, pd.Series, or pd.DataFrame: mol_pct
            If dict or pd.Series:
                Fixed composition for all temperatures

            If pd.DataFrame:
                Temperature-varying composition
                Index = T_C
                Columns = oxides in mol%

        float or ndarray: T_C
            Temperature in degrees C

    Output
    ------
        float or pd.Series
            log10 viscosity in Pa.s
    """

    # Check if scalar input
    scalar_input = np.isscalar(T_C)

    # Convert temperature to ndarray
    T_C = np.atleast_1d(np.asarray(T_C, dtype=float))
    T_K = T_C + 273.15

    # Fixed composition
    if isinstance(mol_pct, (dict, pd.Series)):
        A, B, C, D = hui_ABCD(mol_pct)
        log10_visc_pas = A + B / T_K + np.exp(C + D / T_K)

    # Temperature-varying composition
    elif isinstance(mol_pct, pd.DataFrame):
        mol_pct_df = mol_pct.copy()
        mol_pct_df.index = mol_pct_df.index.astype(float)

        if len(mol_pct_df) != len(T_C):
            raise ValueError(
                "mol_pct dataframe must have one row per temperature in T_C."
            )

        if not np.allclose(mol_pct_df.index.values, T_C):
            raise ValueError(
                "mol_pct dataframe index must match T_C."
            )

        ABCD_df = hui_ABCD_df(mol_pct_df)

        A = ABCD_df["A"].values
        B = ABCD_df["B"].values
        C = ABCD_df["C"].values
        D = ABCD_df["D"].values

        log10_visc_pas = A + B / T_K + np.exp(C + D / T_K)

    else:
        raise TypeError(
            "mol_pct must be dict, pd.Series, or pd.DataFrame."
        )

    # Return float for scalar input
    if scalar_input:
        return float(log10_visc_pas[0])

    # Return series for array input
    return pd.Series(log10_visc_pas, index=T_C, name="log10_visc_Pa_s")


# Helpers
# -------
def hui_ABCD(mol_pct: dict | pd.Series):
    """
    Calculate Hui A, B, C and D coefficients from composition.

    Input
    -----
        dict or pd.Series: mol_pct
            Oxide composition in mol%

    Output
    ------
        tuple[float, float, float, float]
            A, B, C, D
    """

    hui_molfrac = hui_comp_to_molfrac(mol_pct)

    A = float((hui_molfrac * HUI_PARAMS_DF["a"]).sum())
    B = float((hui_molfrac * HUI_PARAMS_DF["b"]).sum())
    C = float((hui_molfrac * HUI_PARAMS_DF["c"]).sum())
    D = float((hui_molfrac * HUI_PARAMS_DF["d"]).sum())

    return A, B, C, D


def hui_ABCD_df(mol_pct_df: pd.DataFrame):
    """
    Calculate Hui A, B, C and D for temperature-varying composition.

    Input
    -----
        pd.DataFrame: mol_pct_df
            Index = T_C
            Columns = oxide names in mol%

    Output
    ------
        pd.DataFrame
            Index = T_C
            Columns = A, B, C, D
    """

    ABCD_dict = {
        "A": [],
        "B": [],
        "C": [],
        "D": [],
    }

    for _, row in mol_pct_df.iterrows():
        A, B, C, D = hui_ABCD(row)

        ABCD_dict["A"].append(A)
        ABCD_dict["B"].append(B)
        ABCD_dict["C"].append(C)
        ABCD_dict["D"].append(D)

    ABCD_df = pd.DataFrame(ABCD_dict, index=mol_pct_df.index)

    return ABCD_df


def hui_comp_to_molfrac(mol_pct: dict | pd.Series):
    """
    Convert oxide mol% composition to Hui grouped mole fractions.

    Input
    -----
        dict or pd.Series: mol_pct
            Oxide composition in mol%

    Output
    ------
        pd.Series
            Hui grouped mole fractions
    """

    # Convert to series and drop blanks
    ox = pd.Series(mol_pct, dtype=float)
    ox = ox.dropna()

    # Get oxides, defaulting missing values to zero
    SiO2 = ox.get("SiO2", 0.0)
    TiO2 = ox.get("TiO2", 0.0)
    Al2O3 = ox.get("Al2O3", 0.0)
    FeO = ox.get("FeO", 0.0)
    Fe2O3 = ox.get("Fe2O3", 0.0)
    MnO = ox.get("MnO", 0.0)
    MgO = ox.get("MgO", 0.0)
    CaO = ox.get("CaO", 0.0)
    Na2O = ox.get("Na2O", 0.0)
    K2O = ox.get("K2O", 0.0)
    P2O5 = ox.get("P2O5", 0.0)

    # Hui grouping
    Na2_K2O = Na2O + K2O
    Na_KAlO2 = 2 * min(Al2O3, Na2_K2O)
    Al2O3ex = max(Al2O3 - Na2_K2O, 0.0)
    Na2_K2Oex = max(Na2_K2O - Al2O3, 0.0)

    # Conver as mol% NOT weight %.
    FeO_T = FeO + 2 * Fe2O3
    Fe_MnO = FeO_T + MnO
    

    hui_comp = pd.Series({
        "SiO2": SiO2,
        "TiO2": TiO2,
        "Na-KAlO2": Na_KAlO2,
        "Al2O3ex": Al2O3ex,
        "Na2-K2Oex": Na2_K2Oex,
        "Fe-MnO": Fe_MnO,
        "MgO": MgO,
        "CaO": CaO,
        "P2O5": P2O5,
    }, dtype=float)

    # Keep only components used in parameter table
    hui_comp = hui_comp.reindex(HUI_PARAMS_DF.index, fill_value=0.0)

    # Normalise to mole fraction
    total = hui_comp.sum()

    if total <= 0:
        raise ValueError(
            "Input composition gives zero total Hui component fraction."
        )

    hui_molfrac = hui_comp / total

    return hui_molfrac


def main():
    """
    Example test block.
    """

    T_C = np.arange(25, 1325, 51)

    mol_pct = {
        "SiO2": 55.83,
        "TiO2": 1.63,
        "Al2O3": 10.86,
        "FeO": 7.89,
        "Fe2O3": 2.05,
        "MnO": 0.18,
        "MgO": 6.44,
        "CaO": 11.09,
        "Na2O": 3.09,
        "K2O": 0.73,
        "P2O5": 0.212,
    }

    visc = visc_hui(mol_pct, T_C)

    print(visc)


if __name__ == "__main__":
    main()