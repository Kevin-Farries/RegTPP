# -*- coding: utf-8 -*-
"""
Operations to normalise and convert between oxide mol% and wt% and calculate 
mixture gfw.

Input dictionaries are in the form: {"SiO2": 49.1, "Al2O3": 16.2, ...}

"""

# Import oxide molar masses
from p01_config.constants import MOLAR_MASS_OX
import math

def _clean_ox_comp(comp: dict[str, float]) -> dict[str, float]:
    
    #Convert values to float and drops None or NaN entries.
    #Keeps zero values.
    cleaned = {}
    for ox, val in comp.items():
        if val is None:
            continue
        
        fval = float(val)
        if math.isnan(fval):
            continue
        
        cleaned[str(ox).strip()] = fval

    if not cleaned:
        raise ValueError("Composition dictionary is empty.")

    return cleaned

def _check_supported_ox (comp: dict[str, float],
                molar_mass_ox: dict[str, float] = MOLAR_MASS_OX) -> None:
    
    # Raise an error if unsupported oxides are present.
    unsupported = [ox for ox in comp if ox not in molar_mass_ox]
    if unsupported:
        raise KeyError(
            f"Unsupported oxides found: {unsupported}. "
            "Add them to MOLAR_MASS_OX before continuing."
        )
        
def normalise_ox_comp_100(comp: dict[str,float]) -> dict[str, float]:
    #Renomalise a composition dictionary to 100%
    comp = _clean_ox_comp(comp)
    
    total = sum(comp.values())
            
    comp = {ox: val*100/total for ox, val in comp.items()}
    
    return comp

def normalise_ox_comp_1(comp: dict[str,float]) -> dict[str, float]:
    #Renomalise a composition dictionary to 100%
    comp = _clean_ox_comp(comp)
    
    total = sum(comp.values())
            
    comp = {ox: val/total for ox, val in comp.items()}
    
    return comp
        
def wt_to_mol (wt_pct: dict[str, float],
               molar_mass_ox: dict[str, float] = MOLAR_MASS_OX) -> dict[str, float]:
    
    #normalises then converts oxide wt% to oxide mol%
    wt_pct = _clean_ox_comp(wt_pct)    
    _check_supported_ox(wt_pct, molar_mass_ox)
    wt_pct = normalise_ox_comp_100(wt_pct)
    
    moles = {}
    for ox, wt in wt_pct.items():
        moles[ox] = wt / molar_mass_ox[ox]
        
    total_moles = sum(moles.values())
    
    mol_pct = {ox: 100.0 * n / total_moles for ox, n in moles.items()}
    
    return mol_pct

def mol_to_wt (mol_pct: dict[str, float],
               molar_mass_ox: dict[str, float] = MOLAR_MASS_OX) -> dict[str, float]:
    
    #normalises then converts oxide mol% to oxide wt%
    mol_pct = _clean_ox_comp(mol_pct)
    _check_supported_ox(mol_pct, molar_mass_ox)
    mol_pct = normalise_ox_comp_100(mol_pct)
    
    mass = {}
    for ox, n in mol_pct.items():
        mass[ox] = n * molar_mass_ox[ox] 
        
    total_wt = sum(mass.values())
    
    wt_pct = {ox: 100 * wt / total_wt for ox, wt in mass.items()}
    
    return wt_pct

def gfw_from_molpct (mol_pct: dict[str, float],
               molar_mass_ox: dict[str, float] = MOLAR_MASS_OX) -> float:
    
    #normalise to 100 pct then determine mixture formula wt
    mol_pct = _clean_ox_comp(mol_pct)
    _check_supported_ox(mol_pct, molar_mass_ox)
    mol_pct = normalise_ox_comp_100(mol_pct)
    
    mol_frac = {ox: val/100 for ox, val in mol_pct.items()}
    
    gfw = sum(mol_frac[ox] * molar_mass_ox[ox] for ox in mol_frac)
    
    return gfw

def gfw_from_wtpct (wt_pct: dict[str, float],
               molar_mass_ox: dict[str, float] = MOLAR_MASS_OX) -> float:
    
    #determines gram forumla weight from oxide wt%
    mol_pct = wt_to_mol(wt_pct=wt_pct, molar_mass_ox = molar_mass_ox)
    gfw = gfw_from_molpct(mol_pct=mol_pct, molar_mass_ox = molar_mass_ox)
    
    return gfw

#Checking script as main

if __name__ == "__main__":

    test_wt_pct = {
        "SiO2": 49.1,
        "TiO2": 1.9,
        "Al2O3": 16.2,
        "Fe2O3": 4.8,
        "FeO": 8.3,
        "MnO": 0.19,
        "MgO": 3.8,
        "CaO": 9.1,
        "Na2O": 2.8,
        "K2O": 1.0,
        "P2O5": 0.44,
    }

    norm_test_wt_pct = normalise_ox_comp_100(test_wt_pct)
    mol_pct = wt_to_mol(test_wt_pct)
    wt_back = mol_to_wt(mol_pct)

    gfw_wt = gfw_from_wtpct(test_wt_pct)
    gfw_mol = gfw_from_molpct(mol_pct)
    
    print("\nNormalised wt%:")
    for k, v in norm_test_wt_pct.items():
        print(f"{k}: {v:.6f}")

    print("\nConverted mol%:")
    for k, v in mol_pct.items():
        print(f"{k}: {v:.6f}")

    print("\nBack-converted wt%:")
    for k, v in wt_back.items():
        print(f"{k}: {v:.6f}")

    print(f"\nGFW from wt%  = {gfw_wt:.6f} g/mol")
    print(f"GFW from mol% = {gfw_mol:.6f} g/mol")
    
    