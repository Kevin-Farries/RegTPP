# -*- coding: utf-8 -*-
"""
Read p02_data/raw/regolith_comp.py df and return a dict of normalised
oxide wt_pct for one sample.

Fe handling:
- "FeO_T"    : return total Fe as FeO-equivalent in FeO row
- "Fe2O3_T"  : return total Fe as Fe2O3-equivalent in Fe2O3 row
- "FeFe2"    : return separate FeO and Fe2O3
- "auto_fe"  : if FeO/Fe2O3 are explicitly given, return them;
               otherwise convert FeO_T or Fe2O3_T to FeO total
- "auto_fe2" : if FeO/Fe2O3 are explicitly given, return them;
               otherwise convert FeO_T or Fe2O3_T to Fe2O3 total
"""

import pandas as pd
from p03_io.regolith_comp_to_df import props_xlsx_to_df
from p01_config.constants import MOLAR_MASS_OX
import warnings

"""
Inputs
------
str: sample - Lunar/simulant regolith name

str: fe_mode - {"FeO_T", "Fe2O3_T", "FeFe2", "auto_fe", "auto_fe2"}

bool: normalise - True to normalise as default

Returns
-------
dict
    Oxide composition for one sample, with keys always in this order:
    ["SiO2", "TiO2", "Al2O3", "Cr2O3", "Fe2O3", "FeO",
     "MnO", "MgO", "CaO", "Na2O", "K2O", "P2O5", "SO3"]
"""

# Constants
# ---------
M_FEO = MOLAR_MASS_OX["FeO"]
M_FE2O3 = MOLAR_MASS_OX["Fe2O3"]

FE2O3_TO_FEO = 2 * M_FEO / M_FE2O3
FEO_TO_FE2O3 = M_FE2O3 / (2 * M_FEO)

OXIDE_ROWS = [
    "SiO2", "TiO2", "Al2O3", "Cr2O3", "Fe2O3", "FeO",
    "MnO", "MgO", "CaO", "Na2O", "K2O", "P2O5", "SO3"
]


# Orchestrator
# -----------
def sample_ox_comp_to_dict(
    sample: str,
    fe_mode: str = "FeFe2",
    normalise: bool = True
) -> dict:

    REGOLITH_COMP_DF = props_xlsx_to_df()

    # Checks
    # ------
    sample = str(sample).strip()
    fe_mode = str(fe_mode).strip()

    valid_modes = ["FeO_T", "Fe2O3_T", "FeFe2", "auto_fe", "auto_fe2"]
    if fe_mode not in valid_modes:
        raise ValueError(
            "fe_mode must be 'FeO_T', 'Fe2O3_T', 'FeFe2', "
            "'auto_fe', or 'auto_fe2'"
        )

    full = REGOLITH_COMP_DF

    if full.empty:
        raise RuntimeError("Composition file was not found")

    full.index = full.index.map(str).str.strip()

    if sample not in full.index:
        raise ValueError(f"{sample} not found in composition data")

    # Extract sample composition
    # --------------------------
    sample_series = full.loc[sample].copy()
    sample_series.name = sample
    sample_series.index = sample_series.index.map(str).str.strip()
    sample_series = pd.to_numeric(sample_series, errors="coerce")

    # Convert Fe format for this sample
    # ---------------------------------
    out = _convert_sample_fe(sample_series, fe_mode)

    # Keep only required oxide rows, in fixed order
    # ---------------------------------------------
    out = out.reindex(OXIDE_ROWS)

    # NaN/None to zero
    # ----------------
    out = out.fillna(0.0)

    # Check total and optionally normalise
    # ------------------------------------
    total = out.sum()

    if total < 95:
        warnings.warn(
            f"{sample}: total oxide wt% = {total:.2f}, which is < 95%. "
            "Composition may be incomplete."
        )

    if normalise:
        if total == 0:
            raise RuntimeError(f"{sample}: cannot normalise, total wt% is zero.")
        out = out / total * 100.0

    return out.to_dict()


# Helpers
# -------
def _has_value(x) -> bool:
    return pd.notna(x) and float(x) != 0.0


def _has_any_explicit_fe(feo, fe2o3) -> bool:
    return _has_value(feo) or _has_value(fe2o3)


def _convert_sample_fe(sample_series: pd.Series, fe_mode: str) -> pd.Series:
    """
    Validate Fe input for one sample and return a series where only FeO and
    Fe2O3 are used in the output.

    Supported modes
    ---------------
    FeO_T:
        Return all Fe as FeO-equivalent in FeO row.
    Fe2O3_T:
        Return all Fe as Fe2O3-equivalent in Fe2O3 row.
    FeFe2:
        Return separate FeO and Fe2O3. Requires explicit FeO/Fe2O3 input.
    auto_fe:
        If explicit FeO/Fe2O3 exist, return them unchanged.
        Otherwise convert FeO_T or Fe2O3_T to FeO total.
    auto_fe2:
        If explicit FeO/Fe2O3 exist, return them unchanged.
        Otherwise convert FeO_T or Fe2O3_T to Fe2O3 total.
    """
    feo_t = sample_series.get("FeO_T", pd.NA)
    fe2o3_t = sample_series.get("Fe2O3_T", pd.NA)
    feo = sample_series.get("FeO", pd.NA)
    fe2o3 = sample_series.get("Fe2O3", pd.NA)

    has_feo_t = _has_value(feo_t)
    has_fe2o3_t = _has_value(fe2o3_t)
    has_explicit = _has_any_explicit_fe(feo, fe2o3)

    # Disallow ambiguous total-Fe input
    if has_feo_t and has_fe2o3_t:
        raise RuntimeError(
            f"{sample_series.name}: both FeO_T and Fe2O3_T are entered. "
            "Only one total-iron field may be provided."
        )

    # For explicit FeO / Fe2O3, allow both together
    # but do not allow explicit + total form together
    if has_explicit and (has_feo_t or has_fe2o3_t):
        raise RuntimeError(
            f"{sample_series.name}: both explicit FeO/Fe2O3 and total-Fe input "
            "were entered. Provide either FeO/Fe2O3 or one of FeO_T/Fe2O3_T."
        )

    if not (has_explicit or has_feo_t or has_fe2o3_t):
        raise RuntimeError(
            f"{sample_series.name}: no Fe input found. Need FeO/Fe2O3, "
            "FeO_T, or Fe2O3_T."
        )

    out = sample_series.copy()

    # Remove total-Fe forms from output representation
    if "FeO_T" in out.index:
        out = out.drop("FeO_T")
    if "Fe2O3_T" in out.index:
        out = out.drop("Fe2O3_T")

    # Ensure Fe rows exist
    out["FeO"] = 0.0
    out["Fe2O3"] = 0.0

    # -------------------------------------------------
    # Case 1: explicit FeO and/or Fe2O3 entered
    # -------------------------------------------------
    if has_explicit:
        feo_val = 0.0 if pd.isna(feo) else float(feo)
        fe2o3_val = 0.0 if pd.isna(fe2o3) else float(fe2o3)

        if fe_mode in ["FeFe2", "auto_fe", "auto_fe2"]:
            out["FeO"] = feo_val
            out["Fe2O3"] = fe2o3_val

        elif fe_mode == "FeO_T":
            out["FeO"] = feo_val + fe2o3_val * FE2O3_TO_FEO
            out["Fe2O3"] = 0.0

        elif fe_mode == "Fe2O3_T":
            out["FeO"] = 0.0
            out["Fe2O3"] = fe2o3_val + feo_val * FEO_TO_FE2O3

        return out

    # -------------------------------------------------
    # Case 2: FeO_T entered
    # -------------------------------------------------
    if has_feo_t:
        feo_t_val = float(feo_t)

        if fe_mode in ["FeO_T", "auto_fe"]:
            out["FeO"] = feo_t_val
            out["Fe2O3"] = 0.0

        elif fe_mode in ["Fe2O3_T", "auto_fe2"]:
            out["FeO"] = 0.0
            out["Fe2O3"] = feo_t_val * FEO_TO_FE2O3

        elif fe_mode == "FeFe2":
            raise RuntimeError(
                f"{sample_series.name}: cannot split FeO_T into FeO and Fe2O3."
            )

        return out

    # -------------------------------------------------
    # Case 3: Fe2O3_T entered
    # -------------------------------------------------
    if has_fe2o3_t:
        fe2o3_t_val = float(fe2o3_t)

        if fe_mode in ["Fe2O3_T", "auto_fe2"]:
            out["FeO"] = 0.0
            out["Fe2O3"] = fe2o3_t_val

        elif fe_mode in ["FeO_T", "auto_fe"]:
            out["FeO"] = fe2o3_t_val * FE2O3_TO_FEO
            out["Fe2O3"] = 0.0

        elif fe_mode == "FeFe2":
            raise RuntimeError(
                f"{sample_series.name}: cannot split Fe2O3_T into FeO and Fe2O3."
            )

        return out

    raise RuntimeError(f"{sample_series.name}: unexpected Fe parsing state.")


# Main as test
# ------------
if __name__ == "__main__":
    print(sample_ox_comp_to_dict(sample="FJS-1", normalise=False, fe_mode="FeFe2"))
    print(sample_ox_comp_to_dict(sample="FJS-1", normalise=False, fe_mode="auto_fe"))
    print(sample_ox_comp_to_dict(sample="FJS-1", normalise=False, fe_mode="auto_fe2"))