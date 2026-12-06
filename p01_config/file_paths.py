# -*- coding: utf-8 -*-
"""
Created on Mon Mar  9 11:57:42 2026

@author: k_far
"""
from pathlib import Path

# Absolute file path to ROOT
ROOT = Path(__file__).resolve().parents[1]

# Paths to input data
ENV_CONDS_PTH = ROOT / "p02_data" / "raw" / "env_data" / "env_conds.xlsx"
REG_COMP_PTH = ROOT / "p02_data" / "raw" / "regolith_data" / "regolith_comp.xlsx"
REG_PHYS_PTH = ROOT / "p02_data" / "raw" / "regolith_data" / "regolith_physical.xlsx"

# Paths to config and constants files
CONST_PTH = ROOT / "p01_config" / "constants.py"
GAS_PROPS_PTH = ROOT / "p02_data" / "raw" / "env_data" / "gas_props.xlsx"
ENDM_PROPS_PTH = ROOT / "p01_config" / "endmember_props.xlsx"
MODEL_SETTINGS_PTH = ROOT / "p01_config" / "model_settings.py"


