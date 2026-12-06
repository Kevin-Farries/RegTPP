# -*- coding: utf-8 -*-
"""
Converts dictionary from "major minerals" used in 
p02_data/raw/regolith_data/regolith_comp.xlsx and converts it to a dictionary 
using appropriate end-members

Keeps glass component by default
"""
def major_m_dict_to_endm(comp_dict: dict, drop_glass: bool = False):
    conversion = {
        "glass": "glass",
        "olivine": "Forsterite",
        "plagioclase": "Anorthite",
        "pyroxene": "Enstatite (ortho)",
        "k_feldspar": "Potassium Feldspar",
        "oxide_minerals": "Ilmenite",   
        }
    
    endm_dict = {}
    
    for mineral, value in comp_dict.items():
        if mineral not in conversion:
            raise ValueError(f"Unknown major mineral: {mineral}")
            
        endm_name = conversion[mineral]
        endm_dict[endm_name] = value
        
    if drop_glass:
        endm_dict.pop("glass", None)    
        
    return endm_dict

# Main_as_test
if __name__ == "__main__":
    
    test_majm = {
        "glass": 0.7,
        "olivine": 5,
        "pyroxene": 26.3,
        "plagioclase": 55.9,
        "k_feldspar": 5,
        "oxide_minerals": 1.5,
        }
    
    print(major_m_dict_to_endm(test_majm,False))
    
        
    
    
