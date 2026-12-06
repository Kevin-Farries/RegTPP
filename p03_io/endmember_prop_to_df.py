    # -*- coding: utf-8 -*-
"""
Excepts endmember properties .xlsx and produces pd.DataFrame.
"""


from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent


# User inputs
# -----------
INPUT_FILE = PROJECT_ROOT / "p01_config/endmember_props.xlsx"
OUTPUT_FILE = Path("endmember_props.py")
DATAFRAME_NAME = "endmember_props_df"


def endmember_props_to_df():

    df = pd.read_excel(INPUT_FILE)
    
    df.columns = (
        df.columns
        .str.strip()
        .str.replace(" ", "_", regex=False)
        .str.replace(",", "", regex=False)
    )
    
    df["End_Member_i"] = df["End_Member_i"].astype(str).str.strip()
    
    df = df.set_index("End_Member_i")
    
    return df

# Main as test
# ------------
if __name__ == "__main__":
    df = endmember_props_to_df()

