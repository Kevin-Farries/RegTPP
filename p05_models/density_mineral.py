# -*- coding: utf-8 -*-
"""
Formulation set out in the paper to determine bulk density from mineral 
endmembers of the simulant.  Endmembers must be entered identically
to the keys in the excel sheet: 
    p01_config/endmember_props.xlsx

Input
-----
Dict: endm_wtpct{
        Olivine: wt%
        Anorthite: wt%
        Enstatite (ortho): wt%
        ...etc
        }

Array: T_C - list of temperatures at which to calculate density


Returns
-------
ndarray: Densities corresponding to the input T_C

"""
# Imports
# -------imp
import numpy as np
import pandas as pd

from p04_preprocessing.mol_wt_vol_conversions_m import (
    wt_to_mol_m,
    gfw_from_wtpct_m    
    )
from p03_io.endmember_prop_to_df import endmember_props_to_df


# Constants and user inputs
# ---------
ALL_ENDMEMBER_PROPS = endmember_props_to_df()
T_r_C = 25 #Reference temperature in degC

# Orchestrator
# ------------
def mineral_density_from_wtpct(endm_wtpct, T_C):
    
    # Keep track of whether input was scalar
    scalar_input = np.isscalar(T_C)
    
    # Temperature as 1D array for vector maths
    T_C = np.atleast_1d(np.asarray(T_C, dtype=float))
    dT = T_C - T_r_C
    
    # Filter DF for only relevant endmembers
    endmembers = list(endm_wtpct.keys())
    
    missing = [sample for sample in endmembers if sample 
               not in ALL_ENDMEMBER_PROPS.index]
    if missing:
        raise KeyError(f"Missing endmembers: {missing}")   
    
    sample_endm_df = ALL_ENDMEMBER_PROPS.loc[endmembers].copy()
    
    # List of volume factors for sample endmembers
    # Bernam gives volume in J/bar - need factor of 10 to get cm3
    Vr_cm3 = sample_endm_df["Vr"].to_numpy()[:, None]*10 
    v_i3 = sample_endm_df["v_i3"].to_numpy()[:, None]
    v_i4 = sample_endm_df["v_i4"].to_numpy()[:, None]
    dT_arr = dT[None,:]

    
    #molar fractions for endmembers
    X_i = pd.Series(wt_to_mol_m(endm_wtpct))/100
    X_i = X_i.reindex(sample_endm_df.index)
    X_arr = X_i.to_numpy()[:,None]
    
    #volume series for each sample
    V_i = Vr_cm3 * (1 + v_i3*dT_arr + v_i4*dT_arr**2)
    
    #Total molar volume in cm3
    V = (X_arr * V_i).sum(axis = 0)
    
    # convert to density
    M_bar = gfw_from_wtpct_m(endm_wtpct)
    rho = M_bar/V
    
    if scalar_input:
        return float(rho[0])
    
    rho_series = pd.Series(rho, index = T_C, name = "rho_m")
    return rho_series


# Main as test
# ------------
if __name__ == "__main__":
    wt_pct = {
        "Forsterite":         5,
        "Enstatite (ortho)":  26,
        "Anorthite":          55.9,
        "Potassium Feldspar": 5,
        "Ilmenite":           1.5
    }
    
    T_C = np.linspace(25, 1025, 51)
    
    
    
    print(mineral_density_from_wtpct(wt_pct, T_C))




