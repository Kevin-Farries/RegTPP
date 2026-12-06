# -*- coding: utf-8 -*-

"""
Bulk glass heat capacity based on chemical composition as mol%. Input dict format
    {"SiO2": 55.83, "Al2O3": 10.86, ...}


Uses equations from Shreiner which were taken from Hemmingway (low temp) and 
Stebbins (high temperature)
    
    Cp = C_p=-2.3173×10^(-2)+2.1270×10^(-3) T+1.5009×10^(-5) T^2-7.3699×10^(-8) +
        +9.6552×10^(-11) T^4 for T < 350 K
    C_p (T)=∑a_i χ_i+∑b_i χ_i T+∑c_i χ_i T^(-2)  per mole for 400 < T < 10000 K 

Inputs
------
    Dict:   Chemical composition (mol%)
    Float or np.nd array:  Temperature (degC) accepts single value or array of values.
    
Outputs
-------
    Float:  Cp (J/g/K)
"""

# Libraries
import os
import pandas as pd
import numpy as np

#Import helper functions
from p04_preprocessing.mol_wt_vol_conversions_ox import(normalise_ox_comp_100,
                        normalise_ox_comp_1, gfw_from_molpct)

#Import co-efficients
from p01_config.file_paths import ROOT
COEEFS_FILEPATH = os.path.join(ROOT,"p05_models", "Cp_bulk_glass_coeffs.csv")
COEFFS = pd.read_csv(COEEFS_FILEPATH)
COEFFS = COEFFS.set_index("Oxide component")

#User settings
LT_HT_CUTOVER_C = 350 - 273.15
CUTOVER_INTERVAL_C = 100
T_UPPER = LT_HT_CUTOVER_C + CUTOVER_INTERVAL_C/2
T_LOWER = LT_HT_CUTOVER_C - CUTOVER_INTERVAL_C/2


# Orchestrator
def Cp_bulk_glass(mol_pct: dict[str, float], T_C: float) -> float:
    T_C = np.asarray(T_C, dtype=float)

    Cp_mass = np.empty_like(T_C, dtype=float)

    mask_lt = T_C < T_LOWER
    mask_int = (T_C >= T_LOWER) & (T_C < T_UPPER)
    mask_ht = T_C >= T_UPPER

    if np.any(mask_lt):
        Cp_mass[mask_lt] = Cp_bulk_glass_LT(T_C[mask_lt])

    if np.any(mask_int):
        Cp_mass[mask_int] = Cp_bulk_glass_INT(mol_pct, T_C[mask_int])

    if np.any(mask_ht):
        Cp_mass[mask_ht] = Cp_bulk_glass_HT(mol_pct, T_C[mask_ht])
        
    Cp_mass_series = pd.Series(Cp_mass, index = T_C, name = "Cp_gl" )

    return Cp_mass_series

    

def Cp_bulk_glass_LT(T_C: float) -> float:
    
    # Mass specific bulk heat capacity in J/g/K for temperatures less than
    # 350 K using for now, but note that this model was developed by fitting to
    # data for bulk regolith, not to glass samples.  
    
    T_K = T_C + 273.15
    Cp_mass = (-2.32e-2 + 2.13e-3*T_K + 1.5e-5*T_K**2 - 7.37e-8*T_K**3 
                + 9.66e-11*T_K**4)
    
    return Cp_mass

def Cp_HT_comp_check(mol_pct: dict[str, float]) -> float:
    omitted = [ox for ox in mol_pct if ox not in COEFFS.index]
    
    if omitted:
        print(
            "WARNING: Cp model coefficients not available for:",
            ", ".join(omitted)
        )
 

def Cp_bulk_glass_HT(mol_pct: dict[str, float], T_C: float) -> float:
    
    # Mass specific bulk glass heat capacity in J/g/K for temperatures greater
    # than 350 K
    mol_pct = normalise_ox_comp_100(mol_pct)
    
    # Determine supported oxides
    supported = [ox for ox in mol_pct if ox in COEFFS.index]
           
    # Extract supported oxides
    mol_pct_supported = {ox: val for ox, val in mol_pct.items() if ox in supported}
    
    # Calculate mixture gfw
    gfw_mix_supported = gfw_from_molpct(mol_pct_supported)
    
    # Calculate molar fractions
    X_supported = normalise_ox_comp_1(mol_pct_supported)
    
    # Calculate T_K from T_C
    T_K = T_C + 273.15
    
    # Calculate molar heat capacity
    Cp_molar = sum(X_supported[ox] * _Cp_oxide(ox, T_K) for ox in supported)
    
    #Caclulate mass specific heat capacity
    Cp_mass = Cp_molar / gfw_mix_supported
    
    return Cp_mass

def Cp_bulk_glass_INT(mol_pct: dict[str, float], T_C: float) -> float:
    # Determines intermediate values between HT and LT across cutover
    # defined in the user imputs
    
        
    Cp_upper = Cp_bulk_glass_HT(mol_pct, T_UPPER)
    Cp_lower = Cp_bulk_glass_LT(T_LOWER)
    
    Cp_mass = np.interp(T_C,[T_LOWER, T_UPPER],[Cp_lower,Cp_upper])
    
    return Cp_mass
    

def _Cp_oxide(oxide, T_K):
    
    #Calculates contribution from each oxide component
    row = COEFFS.loc[oxide]
    return (row["a_i"] + row["b_i"] * T_K + row["c_i"] / (T_K ** 2))

#MAIN as a test
if __name__ == "__main__":
    
    import matplotlib.pyplot as plt

    test_mol_pct = {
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
    
    T_C_min = -100
    T_C_max = 1000
    
    T_vals = np.linspace(T_C_min, T_C_max, 50)
    
    Cp_LT = [Cp_bulk_glass_LT(T) if T <= 75 else None for T in T_vals]
    Cp_HT_comp_check(test_mol_pct)
    Cp_HT = [Cp_bulk_glass_HT(test_mol_pct, T) for T in T_vals]
    Cp_combined = Cp_bulk_glass(test_mol_pct, T_vals)
    
    plt.figure()

    #plt.plot(T_vals, Cp_LT, label="Low-T model")
    #plt.plot(T_vals, Cp_HT, label="High-T model")
    plt.plot(T_vals, Cp_combined, label="Combined model", linestyle="--")
    
    plt.xlabel("Temperature (°C)")
    plt.ylabel("Cp (J/g/K)")
    plt.legend()

    plt.grid(True)
    
    print(Cp_combined)
    
    plt.show()

    
    
    










