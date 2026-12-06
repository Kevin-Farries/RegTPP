# -*- coding: utf-8 -*-
"""
Thermal conductivity of bulk natural silicate glasses from oxide composition 
and temperature using equation k = Dg * rho * Cp. Valid up to glass transition

Inputs
------
    Dict:   mol_pct = composition of glass in mol%
    Float:  T_C = temperature in degrees C
    
Returns
-------
    Float: k_gl = glass thermal conductivity in W/mK
    
Imported modules
----------------
    Cp_bulk_glass.py
    density_glass_fluegel
    diffusivity_glass_sehlke

"""

import pandas as pd

from p05_models.density_glass_fluegel import fluegel_density
from p05_models.Cp_bulk_glass_schreiner import Cp_bulk_glass
from p05_models.diffusivity_glass_sehlke import Dg_sehlke

# Orchestrator
def k_gl(mol_pct: dict[str, float], T_C: float, 
        Dg_model: str = "default") -> float:
    
    rho_g = fluegel_density(mol_pct, T_C) # grams/cm3
    Cp_g = Cp_bulk_glass(mol_pct, T_C) # J / gK
    D_g = Dg_sehlke(T_C, Dg_model) # mm2/s
    
    k_gl = rho_g * (1e6/1e3) * Cp_g * 1e3 * D_g * 1e-6
    
    k_gl_series = pd.Series(k_gl, index = T_C, name = "k_gl")
    
    return k_gl_series

##MAIN as a test
if __name__ == "__main__":
    
    import matplotlib.pyplot as plt
    import numpy as np
    from p04_preprocessing.mol_wt_vol_conversions_ox import wt_to_mol

    FJS_1_mol_pct = {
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
    
    LM_wt_pct = {
        "SiO2": 42.85,
        "TiO2": 9.7,
        "Al2O3": 8.77,
        "Cr2O3": 0.12,
        "FeO": 19.16,
        "Fe2O3": 0,
        "MgO": 5.81,
        "CaO": 12.89,
        "Na2O": 0.35,
        "K2O": 0.18,
        "MnO": 0.1,
        "P2O5": 0.06,
        }
    
    LM_mol_pct = wt_to_mol(LM_wt_pct)
       
    T_C_min = 30
    T_C_max = 1000
    
    T_vals = np.linspace(T_C_min, T_C_max, 50)
    
    k_glass = k_gl(LM_mol_pct, T_vals)
    
    plt.figure()

    plt.plot(T_vals, k_glass, label="Combined model", linestyle="--")
    
    plt.xlabel("Temperature (°C)")
    plt.ylabel("k W/mK")
    plt.legend()

    plt.grid(True)
    print(k_glass)
    
    plt.show()
    