# -*- coding: utf-8 -*-
"""
Input
-----
    mol_pct : dict[str, float]
        Oxide composition in mol%, e.g.
        {"SiO2": 55.83, "Al2O3": 10.86, ...}

    props : str | list[str] | None
        Property or properties to request from GlassPy.
        If None, returns whatever the model predicts by default.

Output
------
    dict with:
        - "prediction": property:value pairs
        - "mol_frac": cleaned input used for GlassPy
        
Properties available in GlassPy predict are:
    
    ['T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10',
    'T11', 'T12', 'Viscosity773K', 'Viscosity873K', 'Viscosity973K',
    'Viscosity1073K', 'Viscosity1173K', 'Viscosity1273K', 'Viscosity1373K',
    'Viscosity1473K', 'Viscosity1573K', 'Viscosity1673K', 'Viscosity1773K',
    'Viscosity1873K', 'Viscosity2073K', 'Viscosity2273K', 'Viscosity2473K',
    'Tg', 'Tmelt', 'Tliquidus', 'TLittletons', 'TAnnealing', 'Tstrain',
    'Tsoft', 'TdilatometricSoftening', 'AbbeNum', 'RefractiveIndex',
    'RefractiveIndexLow', 'RefractiveIndexHigh', 'MeanDispersion',
    'Permittivity', 'TangentOfLossAngle', 'TresistivityIs1MOhm.m',
    'Resistivity293K', 'Resistivity373K', 'Resistivity423K',
    'Resistivity573K', 'Resistivity1073K', 'Resistivity1273K',
    'Resistivity1473K', 'Resistivity1673K', 'YoungModulus', 'ShearModulus',
    'Microhardness', 'PoissonRatio', 'Density293K', 'Density1073K',
    'Density1273K', 'Density1473K', 'Density1673K', 'ThermalConductivity',
    'ThermalShockRes', 'CTEbelowTg', 'CTE328K', 'CTE373K', 'CTE433K',
    'CTE483K', 'CTE623K', 'Cp293K', 'Cp473K', 'Cp673K', 'Cp1073K',
    'Cp1273K', 'Cp1473K', 'Cp1673K', 'TMaxGrowthVelocity',
    'MaxGrowthVelocity', 'CrystallizationPeak', 'CrystallizationOnset',
    'SurfaceTensionAboveTg', 'SurfaceTension1173K', 'SurfaceTension1473K',
    'SurfaceTension1573K', 'SurfaceTension1673K']

"""


from p04_preprocessing.mol_wt_vol_conversions_ox import _clean_ox_comp
from glasspy.predict import GlassNet

model = GlassNet()


# Helpers
# -------

def run_glasspy_pred(mol_pct: dict, props: str | list[str] | None = None) -> dict[str, float]:
    
    #Return dictionary of properties specified by a str or list of strings
    
    mol_pct = _clean_ox_comp(mol_pct)
    
    mol_frac = {ox: val / 100 for ox, val in mol_pct.items()}

    pred = model.predict(mol_frac)
    pred_dict = pred.iloc[0].to_dict()
    #print(pred_dict.keys())
    
    if props is None:
        return pred_dict  
    
    props = [props] if isinstance(props, str) else props
    
    missing = [k for k in props if k not in pred_dict]
    if missing:
        raise KeyError(f"{missing} not available in GlassPy")
    
    result = {prop: pred_dict[prop] for prop in props}
    return result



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
    
    pred = run_glasspy_pred(test_mol_pct, ["YoungModulus", "PoissonRatio", 
                                           "ShearModulus"])
    
    print(pred)







    


