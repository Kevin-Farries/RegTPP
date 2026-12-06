# RegTPP Python prototype

This prototype combines an alphaMELTS calculation and RegTPP property calculation in one command. It is based on the supplied research code and has **not yet been checked against a completed alphaMELTS + RegTPP reference run**. Treat results as provisional until a reference case is compared with the original project.

## Install

1. Install Python 3.10 or newer and make a virtual environment (Windows PowerShell):

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

2. Install alphaMELTS separately. On Windows this runner calls `wsl bash` and requires `run-alphamelts.command` on the WSL `PATH`. On Linux or macOS it requires `run-alphamelts.command` on the native `PATH`. alphaMELTS is not included here. GlassPy may obtain model data on first use; ensure its installation works before a full run.

3. Open `run_parameters.xlsx`. The `Runs` sheet holds the inputs formerly split between `melts_params.xlsx` and `Reg_TPP_run_params.xlsx`. The existing 75 rows are examples; create a new unique `run_ID` for each new run. Enter a sample composition and associated data in the spreadsheets under `p02_data/raw/regolith_data`, and environmental conditions and gas properties under `p02_data/raw/env_data`. `experiment_ID` must be exactly `<sample>_<buffer>`, because that is how the downstream workflow locates alphaMELTS results.

4. Run from this folder:

   ```powershell
   python run_regtpp.py --run-id run_75
   ```

   Results go to `outputs/`; alphaMELTS inputs and results go to `p02_data/raw/aMelts/<sample>_<buffer>/`. Add `--show-plots` to display graphs. Add `--skip-melts` to reuse existing alphaMELTS output in that folder. A missing or failing alphaMELTS command stops the run.

## Parameters

Blank spreadsheet cells use program defaults. `T_aMelts_min_C` defaults to 875 °C; `T_quench_C` may be blank. The columns at the right of `run_parameters.xlsx` match assignments in `p01_config/model_settings.py`. Filling a cell overrides that setting for this command invocation; blank cells retain the default. Boolean values may be entered as TRUE/FALSE. The Wood inputs `f_pore`, `Y_sc`, `epsilon`, and `Gamma_scale` are also passed directly to the conductivity calculation. Repeated calculations of different rows should be made as separate Python processes so imported model constants cannot carry over.

The raw data sheets have inherited formats and data from the research project. Check their existing headings before adding rows. `gas_props.xlsx` has a semicolon separated `Theta_vib_K` column for gases with several modes (for example CO2). Static coefficient tables remain alongside the models that use them.

## Scope and next steps

- The old fitting/validation scripts, archived `SS` revisions, raw alphaMELTS archives and generated figures are excluded.
- Validate a complete example against the original project and record the Python, alphaMELTS and GlassPy versions. Confirm that source data may be redistributed before making the repository public.
- After reference comparisons, expose the validated runner through a small GUI. An executable would still need a supported strategy for alphaMELTS and GlassPy assets.

The original `model_settings.py` remains the source for defaults. This prototype's per-run overrides are applied before model imports, so the command-line runner is the supported entry point.
