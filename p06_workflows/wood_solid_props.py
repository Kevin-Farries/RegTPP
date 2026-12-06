# -*- coding: utf-8 -*-
"""
Determines solid properties.  
Primarily for use in Wood.
Expects an array of temperatures.

Input:
------

    Str: sample_ID - sample ID as per the composition data
    float or np.ndarray: T_C temperature point or linear space of temperatures

   
Output:
-------
         
        Dict: s_props - properties of bulk solid
            {
                float: k - thermal conductivity of solid fraction (W/mK)
                float/ndarray: Cp - heat capacity of solid (J/gK)
                float: E - Youngs modulus (GPa)
                float: nu - Poissons ratio for solid particles
                float: sigma_y - particle yield strength (MPa)
                FLoat: epsilon - solid emissivity
                float: Gamma - solid surface energy
                float: M_bar - solid mean molar mass (g/mol)
                float: rho - solid density
                float: glass_wtpct - weight percent of glass in solid
                float: glass_volpct - volume percent of glass in solid
                },
            }
            
"""


# Imports
# -------
import numpy as np
import pandas as pd



# Constants
# ---------
from p03_io.endmember_prop_to_df import endmember_props_to_df
ENDM_PROPS = endmember_props_to_df()


# Helpers
# -------

# Imports for mineral properties
from p03_io.sample_m_comp_dict import sample_m_comp_to_dict
from p04_preprocessing.major_m_dict_to_endm import (
    major_m_dict_to_endm)
from p04_preprocessing.mol_wt_vol_conversions_m import (
    gfw_from_wtpct_m,
    wt_to_mol_m)
from p05_models.k_bulk_mineral import k_bulk_m
from p05_models.Cp_bulk_mineral import mineral_cp_from_wtpct
from p05_models.elastic_mineral import mineral_elastic_from_wtpct
from p05_models.density_mineral import mineral_density_from_wtpct

# Imports for glass properties
from p03_io.sample_ox_comp_dict import sample_ox_comp_to_dict
from p04_preprocessing.mol_wt_vol_conversions_ox import (
    gfw_from_wtpct,
    wt_to_mol)
from p05_models.Cp_bulk_glass_schreiner import Cp_bulk_glass
from p05_models.density_glass_fluegel import fluegel_density
from p05_models.k_bulk_glass import k_gl
from p05_models.elastic_glass import elastic_gl

# Imports for solid properties
from p04_preprocessing.wt_vol_conversions_endmgl import (
    wt_to_volpct_endmgl
    )
from p05_models.k_bulk_solid import  k_s
from p05_models.elastic_hillaverage import elastic_hillaverage
from p05_models.elastic_mineral import get_sample_endm_props
from p05_models.Gamma_s import Gamma_s
from p05_models.sigma_y_solid import sigma_y_endmgl


# Mineral Orchastrator
# ------------
def get_mineral_props(sample: str, T_C):
    
    # Initialise empty dictionary
    m_props = {
        "endm_wtpct": None, #end member weight percent (no glass)
        "endm_molpct": None, #end member mol percent (no glass)
        "M_bar": None, # mineral mean molar mass (g/mol)
        "rho": None, # mineral density with temp
        "k": None, # thermal conductivity of mineral fraction (W/mK)
        "Cp": None, # heat capacity of mineral fraction (J/gK)
        "E": None, # Youngs modulus (GPa)
        "nu": None, # Poissons ratio for mineral particles
        }
    
    
    m_wtpct = sample_m_comp_to_dict(sample)  
    endm_wtpct = major_m_dict_to_endm(m_wtpct)
    del endm_wtpct["glass"]
       
    endm_wtpct = endm_wtpct
    M_bar = gfw_from_wtpct_m(endm_wtpct)
    endm_molpct = wt_to_mol_m(endm_wtpct)
    rho = mineral_density_from_wtpct(endm_wtpct, T_C)
    k = k_bulk_m(T_C,m_wtpct)
    Cp = mineral_cp_from_wtpct(endm_wtpct, T_C)
    E, nu = mineral_elastic_from_wtpct(endm_wtpct)
    
    m_props.update({
        "endm_wtpct": endm_wtpct,
        "endm_molpct": endm_molpct,
        "M_bar": M_bar,
        "rho": rho,
        "k": k,
        "Cp": Cp,
        "E": E,
        "nu": nu})
    
        
    return m_props


# Glass orchestrator
# ------------------
def get_glass_props(sample: str, T_C):
    
    # Initialise empty dictionary
    gl_props = {
    "wt_pct": None,
    "mol_pct": None,
    "M_bar": None,
    "rho": None,
    "k": None,
    "Cp": None,
    "E": None,
    "nu": None,
    }
    
    gl_wtpct = sample_ox_comp_to_dict(sample, fe_mode = "auto_fe2") #wt% of oxide composition
    gl_molpct = wt_to_mol(gl_wtpct) #mol% of oxide composition
    M_bar = gfw_from_wtpct(gl_wtpct)
    rho = fluegel_density(gl_molpct, T_C)
    k = k_gl(gl_molpct,T_C)
    Cp = Cp_bulk_glass(gl_molpct, T_C)
    E = elastic_gl(gl_molpct)["E_gl"]
    nu = elastic_gl(gl_molpct)["nu_gl"]
    G = elastic_gl(gl_molpct)["G_gl"]
    
    gl_props.update({
        "wt_pct": gl_wtpct,
        "mol_pct": gl_molpct,
        "M_bar": M_bar,
        "rho": rho,
        "k": k,
        "Cp": Cp,
        "E": E,
        "nu": nu,
        "G": G
        })
    
    
           
    return gl_props
        
# Solid orchestrator
# ------------------

def get_solid_props(sample: str, T_C, earth_atmos) -> dict:
    
    #Initialise empty dictionary
    s_props = {
        "wt_pct": None, # wt% of end members and glass
        "vol_pct": None, #Vol% of end members and glass
        "rho": None,
        "k": None,
        "Cp": None,
        "E": None,
        "nu": None,
        "Gamma": None,
        "sigma_y": None,
        "M_bar_RT": None}
    
    # Get glass and mineral properties
    m_props = get_mineral_props(sample, T_C)
    gl_props = get_glass_props(sample, T_C)
    
    # Get glass a mineral composition and convert to endmember and glass comp.
    majm_wtpct = sample_m_comp_to_dict(sample)
    endmgl_wtpct = major_m_dict_to_endm(majm_wtpct)
    endmgl_volpct = wt_to_volpct_endmgl(majm_wtpct, gl_props["mol_pct"])
    glass_phase_volpct = endmgl_volpct["glass"]
    glass_phase_wtpct = endmgl_wtpct["glass"]
    
    # Density
    gl_volfrac = glass_phase_volpct/100
    m_volfrac = 1 - gl_volfrac
    
    rho = 1/(gl_volfrac/gl_props["rho"] + m_volfrac/m_props["rho"])
    
    # Thermal conductivity
    k_gl = gl_props["k"]
    k_m = m_props["k"]
    
    k = k_s(k_gl, k_m, glass_phase_volpct)
    
    # Heat capacity
    gl_wtfrac = glass_phase_wtpct / 100
    m_wtfrac = 1 - gl_wtfrac
    
    Cp = gl_wtfrac*gl_props["Cp"] + m_wtfrac*m_props["Cp"]
    
    # Elastic properties
    # ------------------
    
    # Get sample endmember wt% with and without glass
    endm_wtpct = major_m_dict_to_endm(majm_wtpct, True)
    
    
    # Get endmember elastic propertiess
    el_prop_names = ["E", "nu", "G"]
    endm_props_df = get_sample_endm_props(endm_wtpct)
    endm_props_df = endm_props_df[el_prop_names]
    
    
    # Glass endmember properties to df
    gl_el_props = {k: gl_props[k] for k in el_prop_names}
    gl_props_df = pd.DataFrame(gl_el_props, index=["glass"])
    
    # Endmgl properties combined
    endmgl_props_df = pd.concat([endm_props_df, gl_props_df])
    df = endmgl_props_df
    
    
    # Calculate bulk modulus and add to df
    df["K"] = df["E"]/(3*(1-2*df["nu"]))
    
    # Calculate solid elastic properties
    vol_pct = pd.Series(endmgl_volpct).reindex(df.index)
    vol_pct = vol_pct/vol_pct.sum()*100
    E, nu, K, G = elastic_hillaverage(df, vol_pct)
    
    # Solid surface energy
    Gamma = Gamma_s(endmgl_volpct, T_C, earth_atmos) 
    
    # Solid yield strength at contacts
    sigma_y = sigma_y_endmgl(endmgl_volpct, gl_props["mol_pct"])
    
    # Molar mass
    # ----------

    T_ref = 25  # °C

    # Volume fractions
    gl_volfrac = glass_phase_volpct / 100
    m_volfrac = 1 - gl_volfrac
    
    # RT densities
    rho_gl = fluegel_density(gl_props["mol_pct"], T_ref)
    rho_m  = mineral_density_from_wtpct(m_props["endm_wtpct"], T_ref)
    
    # Mass contributions
    m_gl = gl_volfrac * rho_gl
    m_m  = m_volfrac * rho_m
    
    # Moles
    n_gl = m_gl / gl_props["M_bar"]
    n_m  = m_m  / m_props["M_bar"]
    
    # Mean molar mass of solid
    M_bar_RT = (m_gl + m_m) / (n_gl + n_m)  
    
    
    s_props.update({
        "wt_pct": endmgl_wtpct, # wt% of end members and glass
        "vol_pct": endmgl_volpct, #Vol% of end members and glass
        "rho": rho,
        "k": k,
        "Cp": Cp,
        "E": E,
        "nu": nu,
        "Gamma": Gamma,
        "sigma_y": sigma_y,
        "M_bar_RT": M_bar_RT})
    
    
    return s_props


# Main as test
# ------------
if __name__ == "__main__":
    sample = "LHS-1"
    T_C = np.linspace(25, 1025, 51)
    s_props = get_solid_props(sample, T_C)
    
    print()
    print ("Solid Properties")
    print ("----------------")
    
    for key, val in s_props.items():

        print(f"{key}:")
        print(val)
        print()  # blank line
        
    
    
    

    