# -*- coding: utf-8 -*-
"""
Based on simulant mineral composition and output from k_bulk_glass and
k_bulk mineral, calculate k_solid

Inputs:
    Float or array: k_gl - glass thermal conductivity
    Float or array: k_m - mineral thermal conductivity
    Float: vol_pct_glass - percentage of glass by volumne
    
Output: 
    Array: k_s
"""

# Imports
# -------

import numpy as np

# Orchestrator
def k_s(k_gl: float | np.ndarray, k_m: float | np.ndarray, vol_pct_glass: float):
    
    #Using geometric mean as middle ground for random distribution of glass/min.
    phi = vol_pct_glass/100
    k_s = k_gl**phi * k_m**(1 - phi)
    
    return k_s





    
    

