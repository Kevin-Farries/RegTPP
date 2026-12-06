# -*- coding: utf-8 -*-
"""
Formulation to determine bulk mineral heat capacity from mineral endmembers
of the simulant. Endmembers must be entered identically to the keys in the
excel sheet:
    p01_config/endmember_props.xlsx

Input
-----
Dict: endm_wtpct{
        Forsterite: wt%
        Anorthite: wt%
        Enstatite (ortho): wt%
        ...etc
        }

Array: T_C - list of temperatures at which to calculate Cp

Returns
-------
ndarray: series of Cp values corresponding to the input T_C

Notes
-----
Uses the Berman-style heat capacity form:

    Cp_i = k0 + k1*T_K**(-0.5) + k2*T_K**(-2) + k3*T_K**(-3)

where T_K is temperature in Kelvin.

Bulk Cp is then calculated as the mole-fraction-weighted sum of endmember Cp.
Output units are the same as the endmember coefficients, typically J/mol/K.
"""

# Imports
# -------
import numpy as np
import pandas as pd

from p04_preprocessing.mol_wt_vol_conversions_m import (
    wt_to_mol_m,
    gfw_from_wtpct_m
    )
from p03_io.endmember_prop_to_df import endmember_props_to_df


# Constants and user inputs
# -------------------------
ALL_ENDMEMBER_PROPS = endmember_props_to_df()


# Orchestrator
# ------------
def mineral_cp_from_wtpct(endm_wtpct, T_C):
    """
    Determine bulk molar heat capacity from mineral endmember wt%.

    Parameters
    ----------
    endm_wtpct : dict
        Endmember composition in wt%.
    T_C : array-like
        Temperatures in degC.

    Returns
    -------
    ndarray
        Bulk Cp at each temperature in J/gK
    """

    # Temperature as array for vector maths
    T_C = np.asarray(T_C, float)
    T_K = T_C + 273.15
    T_K_arr = T_K[None, :]

    # Filter DF for only relevant endmembers
    endmembers = list(endm_wtpct.keys())

    missing = [sample for sample in endmembers
               if sample not in ALL_ENDMEMBER_PROPS.index]
    if missing:
        raise KeyError(f"Missing endmembers: {missing}")

    sample_endm_df = ALL_ENDMEMBER_PROPS.loc[endmembers].copy()

    # Cp coefficients for sample endmembers
    k0 = sample_endm_df["k0"].to_numpy()[:, None]
    k1 = sample_endm_df["k1"].to_numpy()[:, None]
    k2 = sample_endm_df["k2"].to_numpy()[:, None]
    k3 = sample_endm_df["k3"].to_numpy()[:, None]

    # Molar fractions for endmembers
    X_i = pd.Series(wt_to_mol_m(endm_wtpct), dtype=float) / 100.0
    X_i = X_i.reindex(sample_endm_df.index)
    X_arr = X_i.to_numpy()[:, None]

    # Cp series for each sample endmember
    Cp_i = (
        k0
        + k1 * T_K_arr**(-0.5)
        + k2 * T_K_arr**(-2.0)
        + k3 * T_K_arr**(-3.0)
    )

    # Total molar Cp (J/mol/K)
    Cp_molar = (X_arr * Cp_i).sum(axis=0)
    
    # Convert to mass-specific Cp (J/g/K)
    M_bar = gfw_from_wtpct_m(endm_wtpct)
    Cp_mass = Cp_molar / M_bar
    
    Cp_series = pd.Series(Cp_mass, index = T_C, name = "Cp_m")

    return Cp_series


# Main as test
# ------------
if __name__ == "__main__":
    endm_wtpct = {
        "Forsterite":         5,
        "Enstatite (ortho)":  26,
        "Anorthite":          55.9,
        "Potassium Feldspar": 5,
        "Ilmenite":           1.5,
    }

    T_C = np.linspace(25, 1025, 51)

    Cp = mineral_cp_from_wtpct(endm_wtpct, T_C)
    print(Cp)