# -*- coding: utf-8 -*-
"""
Major mineral components must be determined by the user from datasheets or rMelts
and entered in p02_data/raw/regolith_data/regolith_comp.xlsx

Input
-----
Dict: wt_pct - mineral and glass contents for sample in question.

Float or array:  T_C - temperature in degC


Returns
-------
Float: k_m or array - bulk thermal conductivity in W/mK.

Notes
-----
input wt_pct values are filtered for major components and renormalised to 1.
CARE: models are in kelvin.  Input T is in C. 

"""

# Libararies
import numpy as np
import pandas as pd


# Constant inputs
# ---------------

# Densities (g/cm3) for volume conversion
RHO = {
    "olivine":          3.32,
    "pyroxene":         3.30,
    "plagioclase":      2.75,
    "oxide_minerals":   4.79,
    "k_feldspar":       2.56
    }

# Ochestrator
# ----------
def k_bulk_m(T_C, wt_pct: dict):
    """Geometric mean of minerals using mineral-only volume fractions."""
    
    
    
    vol_frac = mineral_volume_fractions(wt_pct)
    
    T_C = np.asarray(T_C, float)
    T_K = T_C + 273.15
    
    k_m = (k_olivine(T_K) ** vol_frac["olivine"]) * \
           (k_pyroxene(T_K) ** vol_frac["pyroxene"]) * \
           (k_plagioclase(T_K) ** vol_frac["plagioclase"]) * \
           (k_oxide_minerals(T_K) ** vol_frac["oxide_minerals"]) * \
           (k_k_feldspar(T_K) ** vol_frac["k_feldspar"])   

    k_m_series = pd.Series(k_m, index = T_C, name = "k_m")
    return k_m_series


# Helpers
# -------

# Mineral conductivity models (Kelvin input)
# As determined in "C:\Users\k_far\Dropbox\10 - PhD\
# 00 - Off-Earth Construction\24_Cast masonry units\03 - Analysis\08_thermal conductivity"
# Fits were made to Kelvin.

def k_olivine(T_K):
    return 1.073 + 1391.8 / (158.2 + T_K)

def k_pyroxene(T_K):
    return 1.602 + 1161.0 / (91.5 + T_K)

def k_plagioclase(T_K):
    return 1.8005 + (-5.76671e-5)*T_K

def k_oxide_minerals(T_K):
    return 3.0044 + (-5.609976e-4)*T_K

def k_k_feldspar(T_K):
    return 1.4280 + 1.399227e-3*T_K


def mineral_volume_fractions(wt_pct: dict) -> dict:
    """
    Convert given wt_pct to volume fractions using phi = (wt% / rho).
    Minerals are renormalised to sum to 1
    """
    v_m = {}
    wt_pct_m = {}
    
    wt_pct = {k.lower(): v for k, v in wt_pct.items()}
    
    for m in RHO:
       
        x = wt_pct.get(m, np.nan)
        
        if pd.isna(x):
            raise ValueError(f"{m} is missing from sample LT mineral composition")
        elif not np.isfinite(x) or x < 0:
            raise ValueError(f"{m} must be a finite, non-negative wt%")
        else:
            wt_pct_m[m] = x
            v_m[m] = x / RHO[m]

    sum_wt = sum(wt_pct_m.values())
    
    # Glass is modelled separately. Check coverage of the non-glass portion,
    # rather than rejecting samples merely because they contain > 25% glass.
    # Inputs are wt% of the whole sample; absent glass means mineral-only input.
    glass_wt = wt_pct.get("glass", 0.0)
    if not np.isfinite(glass_wt) or not 0 <= glass_wt <= 100:
        raise ValueError("glass must be a finite wt% between 0 and 100")
    mineral_basis_wt = 100.0 - glass_wt
    if mineral_basis_wt <= 0 or sum_wt <= 0:
        raise ValueError("Mineral conductivity requires a non-zero mineral fraction")
    if sum_wt < 0.75 * mineral_basis_wt:
        raise RuntimeError("Modelled minerals sum to < 75% of the non-glass composition")

    # Calculate volume fraction
    sum_v = sum(v_m.values())
    vol_frac = {m: val / sum_v for m , val in v_m.items()}
    
    return vol_frac

# Main as test
if __name__ == "__main__":
    
    import matplotlib.pyplot as plt
    wt_pct = {
        "glass": 0.7,
        "olivine": 5.0,
        "pyroxene": 26.3,
        "plagioclase": 55.9,
        "oxide_minerals": 1.5,
        "k_feldspar": 1.5}
    
    wt_pct1 = {
        "olivine": 0,
        "pyroxene": 0,
        "plagioclase": 0,
        "oxide_minerals": 0,
        "k_feldspar": 100}
    
    T_C = np.linspace(25, 775, 51)
     
    k_vals = k_bulk_m(T_C, wt_pct)
        
    fig, ax = plt.subplots()
    
    ax.plot(T_C, k_vals, label = "test")
    ax.set_xlabel("T (C)")
    ax.set_ylabel("k (W/mK)")
    ax.legend()
    
    plt.show()
    

