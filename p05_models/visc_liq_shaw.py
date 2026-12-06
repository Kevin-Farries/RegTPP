# -*- coding: utf-8 -*-
"""
Liquid viscosity from Shaw formulation.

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
    Shaw form used here:

        ln(eta_poise) = s * (10000 / T_K) - c_T * s + c_eta

    where:
        c_T = 1.5
        c_eta = -6.40

    and:

        s = X_SiO2 * sum(X_i * s_i0) / (1 - X_SiO2)

    using Shaw mole fractions calculated on the transformed Shaw component
    basis, not directly from the original oxide mol%.

    Shaw basis used here:
        - Al2O3 is converted to hypothetical AlO2 on a twice-moles basis
        - Fe2O3 is converted to hypothetical FeO on an iron-atom basis
          using FeO* = FeO + 2 * Fe2O3
        - FeO and MgO share s_i0 = 3.4
        - Na2O and K2O share s_i0 = 2.8
        - CaO and TiO2 share s_i0 = 4.5

    Output is converted to log10(Pa.s) for consistency with the rest
    of the project.
"""

# Libraries
# ---------
import numpy as np
import pandas as pd


# Constants
# ---------
C_T = 1.5
C_ETA = -6.40

S_I0_DICT = {
    "H2O": 2.0,
    "Na2O": 2.8,
    "K2O": 2.8,
    "Li2O": 2.8,
    "MgO": 3.4,
    "FeO": 3.4,
    "CaO": 4.5,
    "TiO2": 4.5,
    "AlO2": 6.7,
}


# Orchestrator
# ------------
def visc_shaw(mol_pct, T_C):
    """
    Calculate liquid viscosity from Shaw formulation.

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
        s = shaw_s(mol_pct)
        ln_visc_poise = s * (10000.0 / T_K) - C_T * s + C_ETA
        log10_visc_pas = ln_poise_to_log10_pas(ln_visc_poise)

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

        s_series = shaw_s_df(mol_pct_df)
        s = s_series.values

        ln_visc_poise = s * (10000.0 / T_K) - C_T * s + C_ETA
        log10_visc_pas = ln_poise_to_log10_pas(ln_visc_poise)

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
def shaw_s_df(mol_pct_df: pd.DataFrame):
    """
    Calculate Shaw s for temperature-varying composition.

    Input
    -----
        pd.DataFrame: mol_pct_df
            Index = T_C
            Columns = oxide names in mol%

    Output
    ------
        pd.Series
            Shaw s parameter
    """

    s_list = []

    for _, row in mol_pct_df.iterrows():
        s_list.append(shaw_s(row))

    return pd.Series(s_list, index=mol_pct_df.index, name="s")


def shaw_s(mol_pct: dict | pd.Series):
    """
    Calculate Shaw s parameter from composition.

    Input
    -----
        dict or pd.Series: mol_pct
            Oxide composition in mol%

    Output
    ------
        float
            Shaw s parameter
    """

    x = shaw_molfrac(mol_pct)

    X_SiO2 = x.get("SiO2", 0.0)

    if X_SiO2 <= 0:
        raise ValueError("SiO2 must be greater than zero for Shaw viscosity.")

    if X_SiO2 >= 1:
        raise ValueError("SiO2 mole fraction must be less than 1 for Shaw viscosity.")

    # Group Shaw components by shared s_i0
    X_H2O = x.get("H2O", 0.0)
    X_alk = x.get("Na2O", 0.0) + x.get("K2O", 0.0) + x.get("Li2O", 0.0)
    X_MgFe = x.get("MgO", 0.0) + x.get("FeO", 0.0)
    X_CaTi = x.get("CaO", 0.0) + x.get("TiO2", 0.0)
    X_AlO2 = x.get("AlO2", 0.0)

    s = (
        X_SiO2
        * (
            2.0 * X_H2O
            + 2.8 * X_alk
            + 3.4 * X_MgFe
            + 4.5 * X_CaTi
            + 6.7 * X_AlO2
        )
        / (1.0 - X_SiO2)
    )

    return float(s)


def shaw_molfrac(mol_pct: dict | pd.Series):
    """
    Convert oxide mol% composition to Shaw mole fractions.

    Input
    -----
        dict or pd.Series: mol_pct
            Oxide composition in mol%

    Output
    ------
        pd.Series
            Shaw component mole fractions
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
    MgO = ox.get("MgO", 0.0)
    CaO = ox.get("CaO", 0.0)
    Na2O = ox.get("Na2O", 0.0)
    K2O = ox.get("K2O", 0.0)
    Li2O = ox.get("Li2O", 0.0)
    H2O = ox.get("H2O", 0.0)

    # Convert to Shaw component basis before normalising
    shaw_comp = pd.Series({
        "SiO2": SiO2,
        "TiO2": TiO2,
        "AlO2": 2.0 * Al2O3,
        "FeO": FeO + 2.0 * Fe2O3,
        "MgO": MgO,
        "CaO": CaO,
        "Na2O": Na2O,
        "K2O": K2O,
        "Li2O": Li2O,
        "H2O": H2O,
    }, dtype=float)

    total = shaw_comp.sum()

    if total <= 0:
        raise ValueError("Input composition gives zero total Shaw component fraction.")

    shaw_molfrac = shaw_comp / total

    return shaw_molfrac


def ln_poise_to_log10_pas(ln_visc_poise):
    """
    Convert ln(viscosity / poise) to log10(viscosity / Pa.s).

    Input
    -----
        float or ndarray: ln_visc_poise

    Output
    ------
        float or ndarray
            log10 viscosity in Pa.s
    """

    ln_visc_pas = ln_visc_poise + np.log(0.1)
    log10_visc_pas = ln_visc_pas / np.log(10.0)

    return log10_visc_pas


def main():
    """
    Example test block.
    """

    T_C = np.arange(100, 1325, 50)

    mol_pct = {
        "SiO2": 55.83,
        "TiO2": 1.63,
        "Al2O3": 10.86,
        "FeO": 7.89,
        "Fe2O3": 2.05,
        "MgO": 6.44,
        "CaO": 11.09,
        "Na2O": 3.09,
        "K2O": 0.73,
    }

    visc = visc_shaw(mol_pct, T_C)

    print(visc)


if __name__ == "__main__":
    main()