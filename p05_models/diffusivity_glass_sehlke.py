# -*- coding: utf-8 -*-
"""
Diffusivity of glass or melts in mm2/s from temperature for silicate glass 
Sehlke (2020)

Input
-----
    Float: T_C = Temperaure (degC)
    
Returns
------
    Float:  Dg = Diffusivity of glass up to Tg (mm^2/s)
            Dm = Diffusivity of melt
    
"""

import pandas as pd

def Dg_sehlke(T_C: float, model: str = "default") -> float:

    if model == "default":
        # Diffussivity of glass up to Tg based on average of all data in Sehlke 2020
        F, g, H = (2.305, 0.2567, 7.796e-5)
    
    elif model == "LMg":
        # Diffussivity of glass up to Tg based on fit (not averge) to 
        # Low Mg samples in Sehlke 2020
        #F, g, H = (2.2164, 0.2633, 8.8585e-5)  #Values by averaging parameters
        F, g, H = (4.42802, 0.393381, 15.6421e-5)  #Values by fitting all data
        
    elif model == "anorth":
        # Parameters taken from Hoffmeister 2021
        F, g, H = (2.2635, 0.24808, 6.7805e-5)
        
    
    else:
        raise RuntimeError("Diffusivity model not recognised")
    
    T_K = T_C + 273.15
    Dg = F*T_K**(-g) + H*T_K # mm2/s
    
    Dg_series = pd.Series(Dg, index = T_C, name = "D_gl")
    
    return Dg_series


def Dm_sehlke() -> float():
    
    #Diffusivity of melt
    Dm = 0.36 # mm2/s
    
    return Dm

    