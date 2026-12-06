# -*- coding: utf-8 -*-
"""
Determines the average surface energy of the solid phase based
on the volume-weighted mean surface energy of the glass and
end-members

Inputs:
    dict: endmgl_volpct - endmember and glass volume percent
    ndarray: T_C - array of temperatures of interest
    bool: earth_atmos - true if experiment in atmospheric conditions. If false
            assumes vacuum conditions.
    
Output:
    pd.Series - variation in Gamma for the input temperatures

"""

# Libraries
# ---------
import pandas as pd
import numpy as np

# Imports
# -------
from p01_config.constants import (
    Gamma_RT,
    Gamma_HT_GL)
from p01_config.model_settings import(
    T_LOW,
    T_HIGH)
from p03_io.endmember_prop_to_df import endmember_props_to_df


# Constants
# ---------
ENDM_PROPS = endmember_props_to_df()

#Temperatures to transition from LT to HT
T_low = T_LOW
T_high = T_HIGH
EARTH_ATMOS = False

# Orchestrator
# ------------
def Gamma_s(endmgl_volpct: dict, T_C, earth_atmos = EARTH_ATMOS): 
    # Get vol_pct of endmembers and glass as a pd series
    vol_pct = pd.Series(endmgl_volpct)
    vol_frac = vol_pct / vol_pct.sum()
    
    # Get endm HT Gamma
    Gamma_HT_endmgl = ENDM_PROPS["Gamma"].reindex(vol_pct.index)
    Gamma_HT_endmgl.loc["glass"] = Gamma_HT_GL
    
    if Gamma_HT_endmgl.isna().any():
        missing = Gamma_HT_endmgl[Gamma_HT_endmgl.isna()].index.tolist()
        raise ValueError(f"Missing Gamma values for: {missing}")
    
    # average surface energy with temp
    # Do not use T as the Series index, because heating and cooling
    # paths can contain duplicate temperatures.
    Gamma_s_vals = []
    
    for T in T_C:
        if earth_atmos:
            if T < T_low:
                Gamma_endmgl = pd.Series(
                    Gamma_RT,
                    index=Gamma_HT_endmgl.index,
                    dtype=float,
                )
            elif T_low <= T < T_high:
                Gamma_endmgl = Gamma_RT + (
                    (T - T_low) / (T_high - T_low)
                ) * (Gamma_HT_endmgl - Gamma_RT)
            else:
                Gamma_endmgl = Gamma_HT_endmgl
        else:
            Gamma_endmgl = Gamma_HT_endmgl
    
        Gamma = vol_frac.dot(Gamma_endmgl)
        Gamma_s_vals.append(Gamma)
    
    return pd.Series(Gamma_s_vals, dtype=float)
     
    
    



# Main as test
# ------------

if __name__ == "__main__":
    
   
    T_C = np.linspace(25, 1025, 21)
    
    test_majm_voltpct = {
        'glass': 0.7631688595302693, 
        'Forsterite': 4.77163304385275, 
        'Enstatite (ortho)': 25.241681691650765, 
        'Anorthite': 62.2550450671574, 
        'Potassium Feldspar': 6.004600604150757, 
        'Ilmenite': 0.9638707336580553
        }
    
    out = Gamma_s(test_majm_voltpct, T_C, False)
    
    print(out)
    








