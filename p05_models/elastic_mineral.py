# -*- coding: utf-8 -*-
"""
Determine bulk mineral elastic properties from mineral endmembers
of the simulant.


Input
-----
Dict: endm_wtpct{
        Forsterite: wt%
        Anorthite: wt%
        Enstatite (ortho): wt%
        ...etc
        }

Returns
-------
tuple:
    E  - bulk Young's modulus (GPa)
    nu - bulk Poisson's ratio
"""

# Imports
# -------
import numpy as np
import pandas as pd

from p04_preprocessing.mol_wt_vol_conversions_m import wt_to_vol_m
from p03_io.endmember_prop_to_df import endmember_props_to_df
from p05_models.elastic_hillaverage import elastic_hillaverage


# Constants
# ---------
ALL_ENDMEMBER_PROPS = endmember_props_to_df()



# Orchestrator
# ------------
def mineral_elastic_from_wtpct(endm_wtpct):
    """
    Determine bulk Young's modulus and Poisson's ratio from mineral endmember wt%.
    """
    # Get sample endmember properties from all endmember properties
    sample_endm_df = get_sample_endm_props(endm_wtpct)

    # Convert wt% → vol% using your helper
    vol_pct = wt_to_vol_m(endm_wtpct)

    E, nu, _, _ = elastic_hillaverage(sample_endm_df, vol_pct)

    return E, nu

# Helpers
# -------

def get_sample_endm_props(endm_wtpct: dict) -> pd.DataFrame:
    # Filter DF for only relevant endmembers
    endmembers = list(endm_wtpct.keys())

    missing = [sample for sample in endmembers
               if sample not in ALL_ENDMEMBER_PROPS.index]
    if missing:
        raise KeyError(f"Missing endmembers: {missing}")

    sample_endm_df = ALL_ENDMEMBER_PROPS.loc[endmembers].copy()
    
    return sample_endm_df


# Main as test
# ------------
if __name__ == "__main__":
    endm_wtpct = {
        "Forsterite":         5,
        "Enstatite (ortho)":  26,
        "Anorthite":          55.9,
        "Potassium Feldspar": 5,
        "Ilmenite":           1.5,
    }
    
    endm_wtpct2 = {
        "Forsterite":         0,
        "Enstatite (ortho)":  100,
        "Anorthite":          0,
        "Potassium Feldspar": 0,
        "Ilmenite":           0,
    }

    E, nu = mineral_elastic_from_wtpct(endm_wtpct2)

    print("E =", E)
    print("nu =", nu)