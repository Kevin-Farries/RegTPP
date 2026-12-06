# -*- coding: utf-8 -*-
"""
Liquid viscosity from Sehlke formulation for anhydrous silicate liquids.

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
    - Uses the same Sehlke formulation as your previous script
    - Input composition is converted from mol% to mole fraction internally
    - Tg is solved from the Richet / Stebbins heat capacity expressions
    - Scalar T_C gives float output
    - Array-like T_C gives pd.Series output indexed by temperature
"""

# Libraries
# ---------
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import root_scalar


# Constants
# ---------
HERE = Path(__file__).resolve().parent

SEHLKE_PARAMS_DF = pd.read_csv(HERE / "visc_liq_sehlke_params.csv")
RICHET_PARAMS_DF = pd.read_csv(HERE / "visc_liq_sehlke_richet.csv", index_col=0)
STEBBINS_PARAMS_DF = pd.read_csv(HERE / "visc_liq_sehlke_stebbins.csv", index_col=0)
MOLAR_WEIGHTS_DF = pd.read_csv(HERE / "visc_liq_sehlke_molarw.csv", index_col=0)

SEHLKE_PARAMS = dict(zip(SEHLKE_PARAMS_DF["Param"], SEHLKE_PARAMS_DF["Val"]))


# Orchestrator
# ------------
def visc_sehlke(mol_pct, T_C):
    """
    Calculate liquid viscosity from Sehlke formulation.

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
        B_e, S_conf = sehlke_Be_Sconf(mol_pct)
        Tg_C, C_p = sehlke_Tg_Cp(mol_pct)

        log10_visc_pas = (
            -3.34 + B_e / (T_K * (S_conf + C_p * (np.log(T_K) - np.log(Tg_C + 273.15))))
        )
        
        #Clip values over 1000 and replace artifact -ve number with 1000
        log10_visc_pas = pd.Series(log10_visc_pas, index=T_C)
        
        log10_visc_pas = log10_visc_pas.clip(upper=1000)

        log10_visc_pas = log10_visc_pas.where(
            log10_visc_pas.isna() | (log10_visc_pas >= 0),
            1000,
        )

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

        props_df = sehlke_props_df(mol_pct_df)

        B_e = props_df["B_e"].values
        S_conf = props_df["S_conf"].values
        C_p = props_df["C_p (J/molK)"].values
        Tg_K = props_df["Tg (C)"].values + 273.15

        log10_visc_pas = (
            -3.34 + B_e / (T_K * (S_conf + C_p * (np.log(T_K) - np.log(Tg_K))))
        )
        
        #Clip values over 1000 and replace artifact -ve number with 1000
        log10_visc_pas = pd.Series(log10_visc_pas, index=T_C)
        
        log10_visc_pas = log10_visc_pas.clip(upper=1000)

        # Preserve NaN values caused by an unavailable Tg root.
        # Only replace finite, implausibly negative viscosity results.
        log10_visc_pas = log10_visc_pas.where(
            log10_visc_pas.isna() | (log10_visc_pas >= -10),
            1000,
        )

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
def sehlke_props_df(mol_pct_df: pd.DataFrame):
    """
    Calculate Sehlke properties for temperature-varying composition.

    Input
    -----
        pd.DataFrame: mol_pct_df
            Index = T_C
            Columns = oxide names in mol%

    Output
    ------
        pd.DataFrame
            Index = T_C
            Columns = B_e, S_conf, Tg (C), C_p (J/molK)
    """

    props_dict = {
        "B_e": [],
        "S_conf": [],
        "Tg (C)": [],
        "C_p (J/molK)": [],
    }

    for _, row in mol_pct_df.iterrows():
        B_e, S_conf = sehlke_Be_Sconf(row)
        Tg_C, C_p = sehlke_Tg_Cp(row)

        props_dict["B_e"].append(B_e)
        props_dict["S_conf"].append(S_conf)
        props_dict["Tg (C)"].append(Tg_C)
        props_dict["C_p (J/molK)"].append(C_p)

    props_df = pd.DataFrame(props_dict, index=mol_pct_df.index)

    return props_df


def sehlke_Be_Sconf(mol_pct: dict | pd.Series):
    """
    Calculate B_e and S_conf from composition.

    Input
    -----
        dict or pd.Series: mol_pct
            Oxide composition in mol%

    Output
    ------
        tuple[float, float]
            B_e, S_conf
    """

    x = oxide_molfrac(mol_pct)

    # Get oxides, defaulting missing values to zero
    SiO2 = x.get("SiO2", 0.0)
    TiO2 = x.get("TiO2", 0.0)
    Al2O3 = x.get("Al2O3", 0.0)
    FeO = x.get("FeO", 0.0)
    Fe2O3 = x.get("Fe2O3", 0.0)
    MnO = x.get("MnO", 0.0)
    MgO = x.get("MgO", 0.0)
    CaO = x.get("CaO", 0.0)
    Na2O = x.get("Na2O", 0.0)
    K2O = x.get("K2O", 0.0)
    P2O5 = x.get("P2O5", 0.0)
    Cr2O3 = x.get("Cr2O3", 0.0)

    # Same derived terms as old script
    A = Na2O + K2O
    FeO_T = FeO + 0.8998 * Fe2O3
    exCaO = max(CaO - (Al2O3 - Na2O - K2O), 0.0)
    SM = 0.5 * FeO_T + MnO + MgO + CaO + Na2O + K2O
    s4 = (Al2O3 + (FeO_T + MnO + MgO) + CaO - P2O5) * (Na2O + K2O)

    denom_nbot = SiO2 + TiO2 + 2 * Al2O3 + 2 * Cr2O3
    if denom_nbot == 0:
        raise ValueError("Zero denominator in NBO/T calculation.")

    NBO_T = (
        2 * ((FeO_T + MgO + MnO) + CaO + (Na2O + K2O) - Al2O3 - Cr2O3)
        / denom_nbot
    )

    # Sehlke example used percentages in these expressions
    b_1 = (SiO2 + TiO2 + P2O5) * 100 * SEHLKE_PARAMS["b_1"]
    b_2 = Al2O3 * 100 * SEHLKE_PARAMS["b_2"]
    b_3 = FeO_T * 100 * SEHLKE_PARAMS["b_3"]
    b_4 = MgO * 100 * SEHLKE_PARAMS["b_4"]
    b_5 = CaO * 100 * SEHLKE_PARAMS["b_5"]

    if CaO == 0:
        raise ValueError("CaO is zero in Sehlke b_6 term.")

    b_6 = A / CaO * SEHLKE_PARAMS["b_6"]

    if (FeO_T + MgO) == 0:
        raise ValueError("FeO_T + MgO is zero in Sehlke b_7 term.")

    b_7 = exCaO / (FeO_T + MgO) * SEHLKE_PARAMS["b_7"]

    s_1 = (SiO2 + TiO2) * 100 * SEHLKE_PARAMS["s_1"]
    s_2 = SM * 100 * SEHLKE_PARAMS["s_2"]

    if CaO == 0:
        raise ValueError("CaO is zero in Sehlke s_3 term.")

    s_3 = (Na2O / CaO + K2O * 100) * SEHLKE_PARAMS["s_3"]
    s_4 = s4 * 10000 * SEHLKE_PARAMS["s_4"]
    s_5 = NBO_T * SEHLKE_PARAMS["s_5"]

    B_e = b_1 + b_2 + b_3 + b_4 + b_5 + b_6 + b_7
    S_conf = s_1 + s_2 + s_3 + s_4 + s_5

    return B_e, S_conf


def sehlke_Tg_Cp(mol_pct: dict | pd.Series):
    """
    Calculate Tg and C_p from composition.

    Input
    -----
        dict or pd.Series: mol_pct
            Oxide composition in mol%

    Output
    ------
        tuple[float, float]
            Tg (C), C_p (J/molK)
    """

    x = oxide_molfrac(mol_pct)

    def x_element(oxide, mol_frac, Tg_K):
        params = RICHET_PARAMS_DF.loc[oxide]
        return mol_frac * (
            params["a"]
            + params["b"] * Tg_K
            + params["c"] / Tg_K**2
            + params["d"] / Tg_K**0.5
        )

    def oxide_g_atom(oxide, mol_frac):
        return MOLAR_WEIGHTS_DF.loc["no-atoms", oxide] * mol_frac

    def calculate_C_pg_Jgatom(Tg_K):
        C_pg_total = 0.0
        g_atom_total = 0.0

        for oxide in RICHET_PARAMS_DF.index:
            mol_frac = x.get(oxide, 0.0)
            C_pg_total += x_element(oxide, mol_frac, Tg_K)
            g_atom_total += oxide_g_atom(oxide, mol_frac)

        if g_atom_total == 0:
            raise ValueError("Zero gram-atom total in Tg calculation.")

        return C_pg_total / g_atom_total

    def target_function(Tg_K):
        return calculate_C_pg_Jgatom(Tg_K) - 25.19

    # Expanded Tg search bracket.
    #
    # The previous upper limit of 1400 K was too low for some evolved
    # liquid compositions. Some compositions still may not have a valid
    # root, in which case return NaN rather than stopping the full run.
    Tg_lower_K = 500.0
    Tg_upper_K = 2000.0

    f_lower = target_function(Tg_lower_K)
    f_upper = target_function(Tg_upper_K)

    # Bisection requires finite function values with opposite signs.
    if (
        not np.isfinite(f_lower)
        or not np.isfinite(f_upper)
        or np.sign(f_lower) == np.sign(f_upper)
    ):
        return np.nan, np.nan

    result = root_scalar(
        target_function,
        bracket=[Tg_lower_K, Tg_upper_K],
        method="bisect",
    )

    if not result.converged:
        return np.nan, np.nan

    Tg_K = result.root
    
    
    Tg_C = Tg_K - 273.15

    C_pg = 0.0
    for oxide in RICHET_PARAMS_DF.index:
        mol_frac = x.get(oxide, 0.0)
        C_pg += x_element(oxide, mol_frac, Tg_K)

    C_pl = 0.0
    for oxide in STEBBINS_PARAMS_DF.index:
        mol_frac = x.get(oxide, 0.0)
        C_pl += mol_frac * STEBBINS_PARAMS_DF.loc[oxide, "C_pl"]

    C_p = C_pl - C_pg

    return Tg_C, C_p


def oxide_molfrac(mol_pct: dict | pd.Series):
    """
    Convert oxide mol% composition to mole fraction.

    Input
    -----
        dict or pd.Series: mol_pct
            Oxide composition in mol%

    Output
    ------
        pd.Series
            Oxide mole fractions
    """

    x = pd.Series(mol_pct, dtype=float)
    x = x.dropna()

    total = x.sum()

    if total <= 0:
        raise ValueError("Input composition gives zero total oxide fraction.")

    x = x / total

    return x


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

    visc = visc_sehlke(mol_pct, T_C)

    print(visc)


if __name__ == "__main__":
    main()
