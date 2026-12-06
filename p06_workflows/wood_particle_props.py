# -*- coding: utf-8 -*-
"""
Creates input files for regolith particle physical properites

Inputs:
-------
    str: reg_physical - regolith physical profile as per 
            p02_data/raw/regolith_data/regolith_physical.xlsx
            
    
Outputs:
--------
    Dict: particle_props - properties of the bulk regolith
        {
            float: rho_bulk - regolith bulk density (to caclulate phi)
            float: phi_bulk - bulk regolith porosity
            float: Psi - particle sphericity
            float: Omega - particle roundness 
            float: d_25 - lower quartile particle size (micron)
            float: d_50 - median particle size (micron)
            }
        
"""

# Imports
# -------
import pandas as pd


# Constants
# ---------
ALL_PARTICLE_PROPS_DF = pd.read_excel("p02_data/raw/regolith_data/regolith_physical.xlsx",
                                      index_col = "reg_ID")

# Orchestrator
# ------------
def get_particle_props(reg_ID):
    
# Regolith properties    
    particle_props = {
        "Psi": None,
        "Omega": None,
        "D_25": None,
        "D_50": None
        }
       
    reg_props = pd.Series(ALL_PARTICLE_PROPS_DF.loc[reg_ID])
    
    Psi = reg_props["Psi"]
    Omega = reg_props["Omega"]
    D_25 = reg_props["D_25"]
    D_50 = reg_props["D_50"]
    
    particle_props.update({
        "Psi": Psi,
        "Omega": Omega,
        "D_25": D_25,
        "D_50": D_50
        })
    
  
    
    return particle_props


# Main as test
# ------------

if __name__ == "__main__":
    reg_ID = "LHS-1"
    
    particle_props = get_particle_props(reg_ID)
    
    for prop, value in particle_props.items():
        
        print()
        print(f"{prop}: ", value)
    
    
    
    
    
    
    
    
    
    
