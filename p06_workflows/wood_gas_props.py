# -*- coding: utf-8 -*-
"""
Creates input dictionary for gas properites

Inputs:
-------           
    str: env_ID - environmental condition set as per 
            p02_data/raw/env_data/env_conds.xlsx
               
Outputs:
--------
        
    Dict: gas_props - properties of interstitial gass
        {
            str: gas_id
            float: P_mbar: Pressure (mbar)
            float: k_g0: conductivity of gass in free space W/mK
            float: gamma: ratio of specific heats
            float: Pr_gamma_ratio: prandlt number / specific heat ratio
            float: d_gk:   # molecular diameter (m)
            array: alpha_th:  # vibration mode temp (K)
            M_bar: molecular mass (g/mol)
            }
"""

# Imports
# -------
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


# Constants
# ---------
ALL_ENV_CONDS_DF = pd.read_excel(HERE / "p02_data/raw/env_data/env_conds.xlsx", 
                                 index_col = "env_ID")

# Orchestrator
# ------------
def get_gas_props(env_ID):
    
    # Initialise dictionary    
    gas_params = {
        "gas_ID": None,
        "P_mbar": None,  # atmospheric pressure (mbar)
        "k_g0": None,   # (W/mK)
        "gamma": None,  # ratio of specific heats
        "Pr_gamma_ratio": None,
        "d_gk": None, # molecular diameter (m)
        "alpha_th": None, #thermal accomodation co-efficient
        "Theta_vib_K": None, # molecular vibration (Kelvin)
        "M_bar": None
        }  
    
    # Get evn conditions requested
    env_conds = pd.Series(ALL_ENV_CONDS_DF.loc[env_ID])
    
    # Calculate or get parameters
    gas_ID = env_conds["gas"]
    P_mbar = env_conds["P_atm"]
    gas_table = pd.read_excel(HERE / "p02_data/raw/env_data/gas_props.xlsx", index_col="gas_ID")
    gas_props = gas_table.loc[gas_ID].where(pd.notna(gas_table.loc[gas_ID]), None)
    k_g0 = gas_props["k_g0"]
    gamma = gas_props["gamma"]
    Pr_gamma_ratio = gas_props["Pr_gamma_ratio"]
    d_gk = gas_props["d_gk"]
    alpha_th = gas_props["alpha_th"]
    Theta_vib_K = gas_props["Theta_vib_K"]
    if Theta_vib_K is not None:
        values = tuple(float(v) for v in str(Theta_vib_K).split(";"))
        Theta_vib_K = values[0] if len(values) == 1 else values
    M_bar = gas_props["M_bar"]
    
    
    # update dictionary    
    gas_params.update({
        "gas_ID": gas_ID,
        "P_mbar": P_mbar,  
        "k_g0": k_g0,  
        "gamma": gamma,
        "Pr_gamma_ratio": Pr_gamma_ratio,
        "d_gk": d_gk, 
        "alpha_th": alpha_th,
        "Theta_vib_K": Theta_vib_K,
        "M_bar": M_bar
        })    
    
    return gas_params


# Main as test
# ------------

if __name__ == "__main__":
    env_ID = "terra_RT"
    
    gas_params = get_gas_props(env_ID)
    
    for param, value in gas_params.items():
        
        print()
        print(f"{param}: ", value)
        
    
    
    
    
    
