# -*- coding: utf-8 -*-
"""
Solid effective yield strength at contact points from hardness.  
Takes mineral hardness from endmember properties and glass hardness from 
GlassPy. Assumes yield = H/3.  This is not the case on the macro scale
for brittle materials.  However, considered reasonable for the contact points
due to similarity in scale with microhardness testing and because very little
other guidance. 

Find average based on average minimum strength of random contact pairs:
    
    sigma_y_s = sigma(phi_i*phi_j*min(sigma_y_i,sigma_y_j))                          
                      
                          
Inputs
------
    dict: majm_volpct - major mineral and glass vol_pct
    dict: gl_ox_molpct - glass oxide mol_pct
    
    
Output
------
    float: sigma_y_s - solid phase local yield strength for wood (GPa)

"""

# Libraries
# --------
import pandas as pd

# Imports
# -------
from p01_config.constants import H_sigma_ratio
from p03_io.endmember_prop_to_df import endmember_props_to_df
from p05_models.GlassPy import run_glasspy_pred


# Constants
# ---------
ENDM_PROPS =endmember_props_to_df()


# Orchestrator
# ------------
def sigma_y_endmgl(endmgl_volpct: dict, gl_ox_molpct: dict):
    
    #Get vol_pct of endmembers and glass as a pd series
    vol_pct = pd.Series(endmgl_volpct)
    vol_frac = vol_pct / 100
    
    #Add hardness of mineral components to series
    H_endmgl = ENDM_PROPS["H"].reindex(vol_pct.index)  
    
    #Add glass hardness to series
    H_glass = run_glasspy_pred(gl_ox_molpct,"Microhardness")
    H_endmgl["glass"] = H_glass["Microhardness"]
    
    #Calculate sigm_y in GPa
    C = H_sigma_ratio
    sigma_y = H_endmgl/C
    
    sigma_y_s = 0
    
    for i in sigma_y.index:
        for j in sigma_y.index:
            sigma_y_s += vol_frac[i]*vol_frac[j]*min(sigma_y[i],sigma_y[j])
    
    return sigma_y_s

    
# Main as test
# ------------
if __name__ == "__main__":
    
    test_majm_wtpct = {
        'glass': 0.7631688595302693, 
        'Forsterite': 4.77163304385275, 
        'Enstatite (ortho)': 25.241681691650765, 
        'Anorthite': 62.2550450671574, 
        'Potassium Feldspar': 6.004600604150757, 
        'Ilmenite': 0.9638707336580553
        }
       
    test_ox_molpct_gl = {
        "SiO2": 55.83,
        "TiO2": 1.63,
        "Al2O3": 10.86,
        "Cr2O3": 0,
        "FeO": 7.89,
        "Fe2O3": 2.05,
        "MgO": 6.44,
        "CaO": 11.09,
        "Na2O": 3.09,
        "K2O": 0.73,
        "MnO": 0.18,
        "P2O5": 0.212,
    }

    sigma_y = sigma_y_endmgl(test_majm_wtpct, test_ox_molpct_gl)