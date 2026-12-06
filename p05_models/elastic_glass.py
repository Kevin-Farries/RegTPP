# -*- coding: utf-8 -*-
"""
Inputs:
    dict: mol_pct - normalise mol% composition of simulant
    
Output:
    dict:
        E_gl - Glass Young's Modulus (GPa)
        nu_gl - Glass Poisson's ratio
"""

from p05_models.GlassPy import run_glasspy_pred

def elastic_gl(mol_pct: dict):
    
    #Dictionary of elastic properties with keys matching project notation
    
    props = ["YoungModulus", "PoissonRatio", "Microhardness", "ShearModulus"]
    raw_results = run_glasspy_pred(mol_pct, props)
    
    key_map = {
        "YoungModulus": "E_gl",
        "PoissonRatio": "nu_gl",
        "Microhardness": "H_gl",
        "ShearModulus": "G_gl",
        }
    
    #Change nomenclature, convert E to MPa and add yeild strength
    results = {key_map.get(key, key): val for key, val in raw_results.items()}
    
    return results

# Main as test
if __name__ == "__main__":
    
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
    
    print(elastic_gl(test_mol_pct))
