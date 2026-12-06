"""
Read p02_data/raw/regolith_comp.py df and return a dict of (normalised)
glass and mineral wt_pct for one sample. 

Inputs
------
str: sample - Lunar/simulant regolith name
   
bool: normalise -  True to normalise as default   

Returns
-------
dict
    Mineral and glass composition for one sample by wt_%
"""

# Imports
# -------
import pandas as pd
from p03_io.regolith_comp_to_df import props_xlsx_to_df
import warnings

# Constants
# ---------
MINERAL_ROWS = ["glass", "olivine", "pyroxene", "plagioclase", "k_feldspar",
                "oxide_minerals"]

# Orchestrators
# -----------
def sample_m_comp_to_dict(sample: str, normalise: bool = True) -> dict:


    REGOLITH_COMP_DF = props_xlsx_to_df()

    # Checks
    # ------
    sample = str(sample).strip()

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


    # Keep only required mineral rows, in fixed order
    # ---------------------------------------------
    out = sample_series.reindex(MINERAL_ROWS)

    # NaN/None to zero
    # ----------------
    out = out.fillna(0.0)

    # =========================================================
    # Check total and optionally normalise
    # =========================================================

    total = out.sum()

    if total < 80:
        warnings.warn(
            f"{sample}: total mineral wt% = {total:.2f}, which is < 80%. "
            "Composition may be incomplete."
        )

    if normalise:
        if total == 0:
            raise RuntimeError(f"{sample}: cannot normalise, total wt% is zero.")
        out = out / total * 100

    return out.to_dict()


# Main as test
# ------------
if __name__ == "__main__":
    print(sample_m_comp_to_dict(sample="FJS-1", normalise = False))