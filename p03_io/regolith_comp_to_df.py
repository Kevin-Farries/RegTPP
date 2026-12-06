
"""
Takes all composition data from xlsx and stores in a python file that will 
create a dataframe.  Includes oxide and mineral compositions for all samples.
No adjustement of Fe valance. 

Ensure working folder is in p02_data/regolith_data

    Expected input layout
    ---------------------
    First column contains row labels such as:
        Simulant
        SiO2
        TiO2

    Remaining columns contain one simulant per column.

    Inputs
    ----------
    path : str  - input xlsx  file
    
    Output
    -------
    pd.DataFrame
        Rows = simulants
        Columns = composition items


"""

# Library imports
# ---------------
import pandas as pd
from pathlib import Path


# Ensure can find xlsx
# --------------------
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

# User settings
# -------------
COMP_PATH = PROJECT_ROOT / "p02_data/raw/regolith_data/regolith_comp.xlsx"


def props_xlsx_to_df(path: str = COMP_PATH) -> pd.DataFrame:
    # Read a composition xlsx and return a dataframe of simulants x oxides.

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_excel(path, sheet_name=0, header=None)
    df = df.T 

    if df.empty:
        raise RuntimeError("Composition file is empty.")
        
    df = df.set_index(df.columns[0])
    df.columns = df.iloc[0]
    df = df.iloc[1:]
    df.index.name = "sample"
    df.index = df.index.map(str)
    df.columns.name = "property"
    df.columns = df.columns.map(str)
       
    return df

# Main as test
# ------------
if __name__ == "__main__":
    df = props_xlsx_to_df()
    print(df)
