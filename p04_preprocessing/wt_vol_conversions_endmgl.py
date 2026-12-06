# -*- coding: utf-8 -*-
"""
Convert between composition formats for glass and endmembers at room temp.

Inputs:
    dict: majm_wtpct - endm and glass composition by weight 
    dict: gl_ox_molpct - composition of glass phase by oxide mol%
    
    
Outputs:
    float: rho_s_RT - density of the solid phase including glass and endmembers
    dict: endmgl_volpct - endmember and glass composition by volumne
    
"""
# Libraries
# ---------

# Imports
# -------
from p03_io.endmember_prop_to_df import endmember_props_to_df
from p04_preprocessing.mol_wt_vol_conversions_m import(
    rho_from_wtpct_m,
    normalise_m_comp_100,
    RHO_M)
from p04_preprocessing.major_m_dict_to_endm import major_m_dict_to_endm
from p05_models.density_glass_fluegel import ( 
    fluegel_density)

# User inputs
# -----------
T_C = 25 #Temperature at which conversion will be made
ENDM_PROPS = endmember_props_to_df()



# Orchestrators
# -------------
def rho_s_RT(majm_wtpct: dict, gl_ox_molpct: dict):
    
    # Determine the solid density based of fluegel RT for glass phase
    # and major mineral densities for mineral phase.
    
    # Ensure mahm_wtpct is normalised to 100
    majm_wtpct = normalise_m_comp_100(majm_wtpct)
        
    #Get endmember normalised comp without glass
    endm_wtpct = major_m_dict_to_endm(majm_wtpct, True)
       
    # Density of glass component
    rho_gl = fluegel_density(gl_ox_molpct, T_C)
     
    # Get density mineral component density
    rho_m = rho_from_wtpct_m(endm_wtpct)
    
    # Calculate denity of solid phase
    gl_wtpct = majm_wtpct["glass"]
    m_wtpct = sum(v for k, v in majm_wtpct.items() if k!= "glass")
    rho_s_RT = (gl_wtpct + m_wtpct)/(gl_wtpct/rho_gl + (m_wtpct)/rho_m)
    
    return rho_s_RT

def wt_to_volpct_endmgl(majm_wtpct: dict, gl_ox_molpct: dict):
   
    #Determine endmember and glass volume precents
    
    # Ensure majm_wtpct is normalised to 100 and coerce to edmgl_wtpcy
    majm_wtpct = normalise_m_comp_100(majm_wtpct)
    endmgl_wtpct = major_m_dict_to_endm(majm_wtpct, False)
    
    # Get dictionary of endmember densities
    rho_endm = {sample: RHO_M[sample] for sample in endmgl_wtpct 
                if sample != "glass"}
    
    # Density of glass component and add to the dictionary
    rho_gl = fluegel_density(gl_ox_molpct, T_C) 
    rho_endmgl = {**rho_endm, "glass": rho_gl}
    
    #Calculate volumes
    endmgl_vol = {}
    for sample in endmgl_wtpct:
        if sample not in rho_endmgl:
            raise ValueError(f"Missing key in rho_mgl: {sample}")
        endmgl_vol[sample] = endmgl_wtpct[sample] / rho_endmgl[sample]
    total = sum(endmgl_vol.values())
    endmgl_volpct = {sample: val/total*100 for sample, val in endmgl_vol.items()}
    
    return endmgl_volpct
 

# Main as test
# ------------
if __name__ == "__main__":
    
    test_majm_wtpct = {
            "glass": 0.7,
            "olivine": 5,
            "pyroxene": 26.3,
            "plagioclase": 55.9,
            "k_feldspar": 5,
            "oxide_minerals": 1.5,
            }
    
    test_endm_wtpct = {
        'Forsterite': 5, 
        'Enstatite (ortho)': 26.3, 
        'Anorthite': 55.9, 
        'Potassium Feldspar': 5, 
        'Ilmenite': 1.5}
    
    test_ox_wtpct_gl = {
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

    rho_s_RT = rho_s_RT(test_majm_wtpct, test_ox_wtpct_gl)
    print(rho_s_RT)
    
    vol_pct = wt_to_volpct_endmgl(test_majm_wtpct, test_ox_wtpct_gl)
    print(vol_pct)