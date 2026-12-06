# -*- coding: utf-8 -*-
"""
Operations to normalise and convert between mineral mol%, wt% and vol%
and calculate mixture mean molar weight.

Input dictionaries must use endmember names with the same form as
endmember_props.xlsx

Examples
--------
{"Anorthite": 35.0, "Forsterite": 25.0, "Enstatite": 40.0}

Notes
-----
- mol% means mole % of mineral formula units
- wt% means weight %
- vol% means volume %
- Molar masses must be in g/mol
- Densities must be in g/cm3

This script assumes the user has already converted any grouped mineral
fractions (e.g. olivine, pyroxene, plagioclase) into applicable endmember
proportions before using these functions.
"""

# Imports
# -------
import pandas as pd
from p03_io.endmember_prop_to_df import endmember_props_to_df

# Constants
# ---------

# Load required endmember properies as dictionaries
ENDMEMBER_PROPS_DF = endmember_props_to_df()

def _build_MOLAR_MASS_M(df: pd.DataFrame = ENDMEMBER_PROPS_DF) -> dict[str, float]:
    """
    Build mineral molar mass dictionary from dataframe column gfw.
    Drops blank entries.
    """
    if "gfw" not in df.columns:
        raise KeyError("Column 'gfw' not found in endmember properties dataframe.")

    series = pd.to_numeric(df["gfw"], errors="coerce").dropna()

    return series.to_dict()


def _build_RHO_M(df: pd.DataFrame = ENDMEMBER_PROPS_DF) -> dict[str, float]:
    """
    Build mineral density dictionary from dataframe column rho_m.
    Drops blank entries.
    """
    if "rho" not in df.columns:
        raise KeyError("Column 'rho' not found in endmember properties dataframe.")

    series = pd.to_numeric(df["rho"], errors="coerce").dropna()

    return series.to_dict()

MOLAR_MASS_M = _build_MOLAR_MASS_M()
RHO_M = _build_RHO_M()


def _clean_m_comp(comp: dict[str, float]) -> dict[str, float]:
    """
    Convert values to float and drop None entries.
    Keeps zero values.
    """
    cleaned = {}
    for mineral, val in comp.items():
        if val is None:
            continue
        cleaned[str(mineral).strip()] = float(val)

    if not cleaned:
        raise ValueError("Composition dictionary is empty.")

    return cleaned


def _check_supported_m(
    comp: dict[str, float],
    prop_dict: dict[str, float],
    dict_name: str,
) -> None:
    """
    Raise an error if unsupported minerals are present.
    """
    unsupported = [mineral for mineral in comp if mineral not in prop_dict]
    if unsupported:
        raise KeyError(
            f"Unsupported minerals found: {unsupported}. "
            f"Add them to {dict_name} before continuing."
        )


def _check_missing_props_m(
    comp: dict[str, float],
    prop_dict: dict[str, float],
    dict_name: str,
) -> None:
    """
    Raise an error if required properties are missing.
    """
    missing = [mineral for mineral in comp if prop_dict.get(mineral) is None]
    if missing:
        raise ValueError(f"Missing values in {dict_name} for: {missing}")


def normalise_m_comp_100(comp: dict[str, float]) -> dict[str, float]:
    """
    Renormalise a mineral composition dictionary to 100%.
    """
    comp = _clean_m_comp(comp)

    total = sum(comp.values())
    if total == 0:
        raise ValueError("Composition totals to zero.")

    return {mineral: val * 100.0 / total for mineral, val in comp.items()}


def normalise_m_comp_1(comp: dict[str, float]) -> dict[str, float]:
    """
    Renormalise a mineral composition dictionary to sum to 1.
    """
    comp = _clean_m_comp(comp)

    total = sum(comp.values())
    if total == 0:
        raise ValueError("Composition totals to zero.")

    return {mineral: val / total for mineral, val in comp.items()}


def wt_to_mol_m(
    wt_pct: dict[str, float],
    molar_mass_m: dict[str, float] = MOLAR_MASS_M,
) -> dict[str, float]:
    """
    Normalises then converts mineral wt% to mineral mol%.
    """
    wt_pct = _clean_m_comp(wt_pct)
    _check_supported_m(wt_pct, molar_mass_m, "MOLAR_MASS_M")
    _check_missing_props_m(wt_pct, molar_mass_m, "MOLAR_MASS_M")
    wt_pct = normalise_m_comp_100(wt_pct)

    moles = {}
    for mineral, wt in wt_pct.items():
        moles[mineral] = wt / molar_mass_m[mineral]

    total_moles = sum(moles.values())
    if total_moles == 0:
        raise ValueError("Total moles calculated as zero.")

    mol_pct = {mineral: 100.0 * n / total_moles for mineral, n in moles.items()}

    return mol_pct


def mol_to_wt_m(
    mol_pct: dict[str, float],
    molar_mass_m: dict[str, float] = MOLAR_MASS_M,
) -> dict[str, float]:
    """
    Normalises then converts mineral mol% to mineral wt%.
    """
    mol_pct = _clean_m_comp(mol_pct)
    _check_supported_m(mol_pct, molar_mass_m, "MOLAR_MASS_M")
    _check_missing_props_m(mol_pct, molar_mass_m, "MOLAR_MASS_M")
    mol_pct = normalise_m_comp_100(mol_pct)

    mass = {}
    for mineral, n in mol_pct.items():
        mass[mineral] = n * molar_mass_m[mineral]

    total_mass = sum(mass.values())
    if total_mass == 0:
        raise ValueError("Total mass calculated as zero.")

    wt_pct = {mineral: 100.0 * wt / total_mass for mineral, wt in mass.items()}

    return wt_pct


def wt_to_vol_m(
    wt_pct: dict[str, float],
    rho_M: dict[str, float] = RHO_M,
) -> dict[str, float]:
    """
    Normalises then converts mineral wt% to mineral vol%.
    """
    wt_pct = _clean_m_comp(wt_pct)
    _check_supported_m(wt_pct, rho_M, "RHO_M")
    _check_missing_props_m(wt_pct, rho_M, "RHO_M")
    wt_pct = normalise_m_comp_100(wt_pct)

    volumes = {}
    for mineral, wt in wt_pct.items():
        volumes[mineral] = wt / rho_M[mineral]

    total_vol = sum(volumes.values())
    if total_vol == 0:
        raise ValueError("Total volume calculated as zero.")

    vol_pct = {mineral: 100.0 * vol / total_vol for mineral, vol in volumes.items()}

    return vol_pct


def vol_to_wt_m(
    vol_pct: dict[str, float],
    rho_M: dict[str, float] = RHO_M,
) -> dict[str, float]:
    """
    Normalises then converts mineral vol% to mineral wt%.
    """
    vol_pct = _clean_m_comp(vol_pct)
    _check_supported_m(vol_pct, rho_M, "RHO_M")
    _check_missing_props_m(vol_pct, rho_M, "RHO_M")
    vol_pct = normalise_m_comp_100(vol_pct)

    mass = {}
    for mineral, vol in vol_pct.items():
        mass[mineral] = vol * rho_M[mineral]

    total_mass = sum(mass.values())
    if total_mass == 0:
        raise ValueError("Total mass calculated as zero.")

    wt_pct = {mineral: 100.0 * wt / total_mass for mineral, wt in mass.items()}

    return wt_pct


def mol_to_vol_m(
    mol_pct: dict[str, float],
    molar_mass_m: dict[str, float] = MOLAR_MASS_M,
    rho_M: dict[str, float] = RHO_M,
) -> dict[str, float]:
    """
    Normalises then converts mineral mol% to mineral vol%.

    Uses:
        volume ~ moles * molar_mass / density
    """
    mol_pct = _clean_m_comp(mol_pct)
    _check_supported_m(mol_pct, molar_mass_m, "MOLAR_MASS_M")
    _check_supported_m(mol_pct, rho_M, "RHO_M")
    _check_missing_props_m(mol_pct, molar_mass_m, "MOLAR_MASS_M")
    _check_missing_props_m(mol_pct, rho_M, "RHO_M")
    mol_pct = normalise_m_comp_100(mol_pct)

    volumes = {}
    for mineral, n in mol_pct.items():
        volumes[mineral] = n * molar_mass_m[mineral] / rho_M[mineral]

    total_vol = sum(volumes.values())
    if total_vol == 0:
        raise ValueError("Total volume calculated as zero.")

    vol_pct = {mineral: 100.0 * vol / total_vol for mineral, vol in volumes.items()}

    return vol_pct


def vol_to_mol_m(
    vol_pct: dict[str, float],
    molar_mass_m: dict[str, float] = MOLAR_MASS_M,
    rho_M: dict[str, float] = RHO_M,
) -> dict[str, float]:
    """
    Normalises then converts mineral vol% to mineral mol%.

    Uses:
        moles ~ volume * density / molar_mass
    """
    vol_pct = _clean_m_comp(vol_pct)
    _check_supported_m(vol_pct, molar_mass_m, "MOLAR_MASS_M")
    _check_supported_m(vol_pct, rho_M, "RHO_M")
    _check_missing_props_m(vol_pct, molar_mass_m, "MOLAR_MASS_M")
    _check_missing_props_m(vol_pct, rho_M, "RHO_M")
    vol_pct = normalise_m_comp_100(vol_pct)

    moles = {}
    for mineral, vol in vol_pct.items():
        moles[mineral] = vol * rho_M[mineral] / molar_mass_m[mineral]

    total_moles = sum(moles.values())
    if total_moles == 0:
        raise ValueError("Total moles calculated as zero.")

    mol_pct = {mineral: 100.0 * n / total_moles for mineral, n in moles.items()}

    return mol_pct


def gfw_from_molpct_m(
    mol_pct: dict[str, float],
    molar_mass_m: dict[str, float] = MOLAR_MASS_M,
) -> float:
    """
    Normalise to 100% then determine mixture mean molar mass.
    """
    mol_pct = _clean_m_comp(mol_pct)
    _check_supported_m(mol_pct, molar_mass_m, "MOLAR_MASS_M")
    _check_missing_props_m(mol_pct, molar_mass_m, "MOLAR_MASS_M")
    mol_pct = normalise_m_comp_100(mol_pct)

    mol_frac = {mineral: val / 100.0 for mineral, val in mol_pct.items()}

    gfw = sum(mol_frac[mineral] * molar_mass_m[mineral] for mineral in mol_frac)

    return gfw


def gfw_from_wtpct_m(
    wt_pct: dict[str, float],
    molar_mass_m: dict[str, float] = MOLAR_MASS_M,
) -> float:
    """
    Determine mixture mean molar mass from wt%.
    """
    mol_pct = wt_to_mol_m(wt_pct=wt_pct, molar_mass_m=molar_mass_m)
    gfw = gfw_from_molpct_m(mol_pct=mol_pct, molar_mass_m=molar_mass_m)

    return gfw


def gfw_from_volpct_m(
    vol_pct: dict[str, float],
    molar_mass_m: dict[str, float] = MOLAR_MASS_M,
    rho_M: dict[str, float] = RHO_M,
) -> float:
    """
    Determine mixture mean molar mass from vol%.
    """
    mol_pct = vol_to_mol_m(
        vol_pct=vol_pct,
        molar_mass_m=molar_mass_m,
        rho_M=rho_M,
    )
    gfw = gfw_from_molpct_m(mol_pct=mol_pct, molar_mass_m=molar_mass_m)

    return gfw

def rho_from_wtpct_m(
    wt_pct: dict[str, float],
    rho_M: dict[str, float] = RHO_M,
) -> float:
    """
    Determine mixture density (g/cm3) from mineral wt%.

    Uses:
        rho = 1 / sum_i (w_i / rho_i)

    where w_i are mass fractions (normalised wt% / 100).

    Returns
    -------
    float
        Mixture density in g/cm3
    """

    wt_pct = _clean_m_comp(wt_pct)
    _check_supported_m(wt_pct, rho_M, "RHO_M")
    _check_missing_props_m(wt_pct, rho_M, "RHO_M")
    wt_pct = normalise_m_comp_100(wt_pct)

    # Convert to mass fractions
    wt_frac = {mineral: wt / 100.0 for mineral, wt in wt_pct.items()}

    denom = 0.0
    for mineral, w in wt_frac.items():
        denom += w / rho_M[mineral]

    if denom == 0:
        raise ValueError("Density calculation failed: denominator is zero.")

    rho_mix = 1.0 / denom

    return rho_mix


# Checking script as main
if __name__ == "__main__":

    print("\nLoaded endmember properties dataframe:")
    print(ENDMEMBER_PROPS_DF.head())

    print("\nMOLAR_MASS_M:")
    for k, v in list(MOLAR_MASS_M.items())[:10]:
        print(f"{k}: {v}")

    print("\nRHO_M:")
    for k, v in list(RHO_M.items())[:10]:
        print(f"{k}: {v}")

    test_wt_pct = {
        "Anorthite": 35.0,
        "Forsterite": 25.0,
        "Enstatite (ortho)": 20.0,
        "Diopside": 15.0,
        "Ilmenite": 5.0,
    }

    norm_test_wt_pct = normalise_m_comp_100(test_wt_pct)
    mol_pct = wt_to_mol_m(test_wt_pct)
    vol_pct = wt_to_vol_m(test_wt_pct)

    wt_back_from_mol = mol_to_wt_m(mol_pct)
    wt_back_from_vol = vol_to_wt_m(vol_pct)

    gfw_wt = gfw_from_wtpct_m(test_wt_pct)
    gfw_mol = gfw_from_molpct_m(mol_pct)
    gfw_vol = gfw_from_volpct_m(vol_pct)

    print("\nNormalised wt%:")
    for k, v in norm_test_wt_pct.items():
        print(f"{k}: {v:.6f}")

    print("\nConverted mol%:")
    for k, v in mol_pct.items():
        print(f"{k}: {v:.6f}")

    print("\nConverted vol%:")
    for k, v in vol_pct.items():
        print(f"{k}: {v:.6f}")

    print("\nBack-converted wt% from mol%:")
    for k, v in wt_back_from_mol.items():
        print(f"{k}: {v:.6f}")

    print("\nBack-converted wt% from vol%:")
    for k, v in wt_back_from_vol.items():
        print(f"{k}: {v:.6f}")

    print(f"\nGFW from wt%  = {gfw_wt:.6f} g/mol")
    print(f"GFW from mol% = {gfw_mol:.6f} g/mol")
    print(f"GFW from vol% = {gfw_vol:.6f} g/mol")