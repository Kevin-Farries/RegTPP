# -*- coding: utf-8 -*-
"""
Fluegel's model for bulk glass density at room temp and CTE below Tg.

Input
-----
Dict:   mol_PCT = oxide composition in normalised mol%
Float or ndarray:  T_C = temperature in degrees C

Returns
-------
Fluegel_density_params:
Dict:
    rho_293K_g_cm3:     glass density at room 25 degC
    CTE_g_perK:         glass CTE below Tg

fluegel_density:
Float or pd.Series:
    rho_g:              glass density at temp T in g/cm3
"""
# Libraries
import os
import re
import numpy as np
import pandas as pd

#File paths to coeffs
from p01_config.file_paths import ROOT
DENSITY_COEFFS_CSV = os.path.join(ROOT, "p05_models", "density_glass_fluegel_roomT_coeffs.csv")
ALPHA_COEFFS_CSV   = os.path.join(ROOT, "p05_models", "density_glass_fluegel_alpha_coeffs.csv")

# Regex for terms like (Na2O)^2
_term_pow_re = re.compile(r"^\((?P<ox>[A-Za-z0-9]+)\)\^(?P<pow>[0-9]+)$")


# Orchestrator
def fluegel_density(mol_pct: dict[str, float], T_C):
    
    # Calculates density at specific temperature(s)
    rho_CTE = fluegel_density_params(mol_pct)
    rho_293 = rho_CTE["rho_293K_g_cm3"]
    CTE = rho_CTE["CTE_g_perK"]
    
    T_ref_C = 20
    
    # Scalar input -> scalar output
    if np.isscalar(T_C):
        rho_g = rho_293 / (1 + 3 * (T_C - T_ref_C) * CTE)
        return float(rho_g)
    
    # Array-like input -> Series output
    T_C = np.asarray(T_C, dtype=float)
    rho_g = rho_293 / (1 + 3 * (T_C - T_ref_C) * CTE)
    rho_g_series = pd.Series(rho_g, index=T_C, name="rho_gl")
    
    return rho_g_series


def fluegel_density_params(mol_pct: dict[str, float]) -> dict[str, float]:
    #Outputs RT density and CTE for glass composition
    if not isinstance(mol_pct, dict):
        raise TypeError("mol_pct must be a dictionary of oxide mol%")

    density_coeffs = load_coeffs(DENSITY_COEFFS_CSV)
    alpha_coeffs = load_coeffs(ALPHA_COEFFS_CSV)

    rho_ref_g_cm3 = density_roomT_from_molpct(mol_pct, density_coeffs)
    alpha_g_1_perK = alpha_g_from_molpct(mol_pct, alpha_coeffs)

    return {
        "rho_293K_g_cm3": rho_ref_g_cm3,
        "CTE_g_perK": alpha_g_1_perK,
    }

# Helpers
def load_coeffs(path: str) -> pd.DataFrame:
    """
    Expects CSV with columns: term_type, term, coefficient
    term_type: linear | squared | cross | ...
    term: b0, Remainder, oxide name, (Oxide)^2 formatted as "(Oxide)^2", cross as "A*B"
    """
    coeffs = pd.read_csv(path)
    
    coeffs["term_type"] = coeffs["term_type"].astype(str).str.strip().str.lower()
    coeffs["term"] = coeffs["term"].astype(str).str.strip()
    coeffs["coefficient"] = pd.to_numeric(coeffs["coefficient"], errors="coerce")
    
    coeffs = coeffs.dropna(subset=["coefficient"])

    return coeffs


def eval_term(term: str, C: dict[str, float]) -> float:
    """
    Evaluate one Fluegel term using the composition dictionary C.
    """
    
    if term == "b0":
        return 1.0

    if term.strip().lower() == "remainder":
        return float(C.get("Remainder", 0.0))

    m = _term_pow_re.match(term)
    if m:
        ox = m.group("ox")
        p = int(m.group("pow"))
        return float(C.get(ox, 0.0)) ** p

    if "*" in term:
        parts = term.split("*")
        val = 1.0
        for part in parts:
            val *= float(C.get(part.strip(), 0.0))
        return val

    return float(C.get(term, 0.0))


def compute_remainder(
    mol_pct: dict[str, float], coeffs: pd.DataFrame) -> dict[str, float]:
    """
    Preserve Fluegel remainder logic:
      - use mol% on original 0-100 basis
      - exclude SiO2 variable and do not renormalise others
      - compute Remainder from explicit linear terms in coeffs
        (excluding Remainder and b0)
    """
    Cfull = {k: float(v) for k, v in mol_pct.items()}

    SiO2 = float(Cfull.get("SiO2", 0.0))

    # Remove SiO2 from active variable set
    C = {k: v for k, v in Cfull.items() if k != "SiO2"}

    linear_terms = coeffs.loc[coeffs["term_type"] == "linear", "term"].tolist()
    explicit_linear = [
        t for t in linear_terms
        if t.strip().lower() != "remainder" and t != "b0"
    ]

    known_sum = sum(C.get(ox, 0.0) for ox in explicit_linear)
    C["Remainder"] = max(0.0, 100.0 - SiO2 - known_sum)

    return C


def density_roomT_from_molpct(mol_pct: dict[str, float], 
                              coeffs: pd.DataFrame) -> float:
    
    C = compute_remainder(mol_pct, coeffs)
    
    rho = 0.0
    
    for _, row in coeffs.iterrows():
        rho += float(row["coefficient"]) * eval_term(row["term"], C)
    return rho  # g/cm3


def alpha_g_from_molpct(mol_pct: dict[str, float], coeffs: pd.DataFrame) -> float:
    C = compute_remainder(mol_pct, coeffs)
    alpha_ppm_perK = 0.0
    for _, row in coeffs.iterrows():
        alpha_ppm_perK += float(row["coefficient"]) * eval_term(row["term"], C)
    return alpha_ppm_perK * 1e-6  # ppm/K -> 1/K