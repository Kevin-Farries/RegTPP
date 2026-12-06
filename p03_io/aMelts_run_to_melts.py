"""
Produce alphaMELTS input files for a given run table entry.

Creates:
    - run-specific folder in p02_data/raw/aMelts
    - .melts file containing bulk composition and run conditions
    - alphamelts_settings.txt containing fixed alphaMELTS settings

Current implementation:
    - isobaric run
    - run-specific temperature, pressure, and fO2 settings written directly
      to the .melts file
    - fixed alphaMELTS settings file reproduced for each run

Notes:
    - This is intended for the current alphaMELTS workflow being used here.
    - The .melts file contains both composition and run details.
    - The settings file is static and contains only the minimal
      alphaMELTS settings required for the run.
"""

# Libraries
# ---------
from __future__ import annotations
import math
from pathlib import Path
import pandas as pd
import subprocess
from pathlib import PureWindowsPath

# Imports
# -------
from p03_io.sample_ox_comp_dict import sample_ox_comp_to_dict


HERE = Path(__file__).resolve().parents[1]
AMELTS_IO_PATH = HERE / "p02_data" / "raw" / "aMelts"


# Orchestrator
# ------------
def run_to_aMelts_input(
    run_params: pd.Series,
    *,
    run_alphamelts: bool = False,
    show_output: bool = True,
) -> dict[str, str]:
    """
    Generate alphaMELTS input files for one run.

    Inputs
    ------
    run_params : pd.Series
        Row from the run table.
    run_alphamelts : bool
        If True, execute alphaMELTS after writing the files.
    show_output : bool
        If True, stream alphaMELTS output to the Python console.
    """

    experiment_id = str(run_params["experiment_ID"])

    oxide_comp = sample_ox_comp_to_dict(run_params["sample"], "auto_fe2")

    solidus_T_C = run_params.get("Solidus", None)
    if pd.isna(solidus_T_C):
        solidus_T_C = None
    else:
        solidus_T_C = float(solidus_T_C)
        
    retain_buffer_below_solidus = (
        str(run_params.get("Buffer-below-s", ""))
        .strip()
        .lower()
        == "y"
    )       

    out = write_alphamelts_files(
        folder=AMELTS_IO_PATH,
        name=experiment_id,
        oxide_comp=oxide_comp,
        title=experiment_id,
        start_T_C=float(run_params["rMelts_start_T"]),
        end_T_C=float(run_params["rMelts_finish_T"]),
        step_T_C=float(run_params["rMelts_inc_T"]),
        pressure_bar=float(run_params["rMelts_P_bar"]),
        log_fo2_path=run_params["buffer"],
        log_fo2_delta=run_params.get("rMelts_fO2_offset"),
        solidus_T_C=solidus_T_C,
        retain_buffer_below_solidus=retain_buffer_below_solidus,
    )

    print()
    print("aMELTS files written:")
    for key, value in out.items():
        print(f"  {key}: {value}")

    if run_alphamelts:
        return_code = run_alphamelts_case_wsl(out, show_output=show_output)
        if return_code != 0:
            raise RuntimeError(f"alphaMELTS failed (exit code {return_code}); inspect {out['output_folder']}")

    return out


# Helpers
# -------
def write_alphamelts_files(
    folder: Path,
    name: str,
    oxide_comp: dict[str, float],
    *,
    title: str | None = None,
    start_T_C: float = 1600.0,
    end_T_C: float = 800.0,
    step_T_C: float = 1.0,
    pressure_bar: float = 1.0,
    log_fo2_path: str | None = "None",
    log_fo2_delta: float | None = None,
    solidus_T_C: float | None = None,
    retain_buffer_below_solidus: bool = False,
) -> dict[str, str]:
    """
    Write the alphaMELTS .melts file, static settings file output folder and 
    batch files.

    Inputs
    ------
    folder : Path
        Root folder for aMelts input/output.
    name : str
        Run / experiment name.
    oxide_comp : dict[str, float]
        Bulk composition in wt% oxides or grams, depending on convention.
    title : str | None
        Optional title for the .melts file.
    start_T_C : float
        Starting temperature in deg C.
    end_T_C : float
        Final temperature in deg C.
    step_T_C : float
        Temperature increment written directly to the .melts file.
    pressure_bar : float
        Constant pressure in bar.
    log_fo2_path : str | None
        Buffer name, e.g. "FMQ", "NNO", "IW", or "None".
    log_fo2_delta : float | None
        Optional offset from the selected buffer.

    Outputs
    -------
    dict[str, str]
        Paths to files written.
    """

    oxides = oxide_comp.copy()

    # Create run-specific folder
    run_folder = folder / name
    run_folder.mkdir(parents=True, exist_ok=True)
    
    # Create supporting alphaMELTS batch structure
    output_folder = run_folder / "output"
    output_folder.mkdir(exist_ok=True)
    
    auto_batch_path = run_folder / "auto_batch.txt"
    auto_batch_path.write_text("", encoding="utf-8")

    melts_path = run_folder / f"{name}.melts"
    settings_path = run_folder / "alphamelts_settings.txt"
    
    if solidus_T_C is None:
        batch_file_path = run_folder / "batch_file_0.txt"
    else:
        batch_file_path = run_folder / "batch_file_solidus.txt"
    

    write_melts_file(
        path=melts_path,
        name=name,
        title=title,
        oxide_comp=oxides,
        start_T_C=float(start_T_C),
        end_T_C=float(end_T_C),
        step_T_C=float(step_T_C),
        pressure_bar=float(pressure_bar),
        log_fo2_path=log_fo2_path,
        log_fo2_delta=log_fo2_delta,
    )

    write_settings_file(path=settings_path)
    
    if solidus_T_C is None:
        write_batch_file_0(
            path=batch_file_path,
            melts_filename=f"{name}.melts",
        )
    else:
        write_batch_file_solidus(
            path=batch_file_path,
            melts_filename=f"{name}.melts",
            solidus_T_C=solidus_T_C,
            finish_T_C=float(end_T_C),
            retain_buffer_below_solidus=retain_buffer_below_solidus,
        )

    return {
        "run_folder": str(run_folder),
        "output_folder": str(output_folder),
        "auto_batch_file": str(auto_batch_path),
        "melts_file": str(melts_path),
        "settings_file": str(settings_path),
        "batch_file": str(batch_file_path),
    }


def write_melts_file(
    path: Path,
    name: str,
    title: str | None,
    oxide_comp: dict[str, float],
    start_T_C: float,
    end_T_C: float,
    step_T_C: float,
    pressure_bar: float,
    log_fo2_path: str | None,
    log_fo2_delta: float | None,
) -> None:
    """
    Write alphaMELTS .melts file.

    The .melts file contains:
        - title
        - initial bulk composition
        - run-specific temperature and pressure settings
        - optional fO2 buffer information

    In the current workflow, run details are written directly to this file,
    while alphamelts_settings.txt is reproduced as a fixed minimal template.
    """

    preferred = [
        "SiO2", "TiO2", "Al2O3",
        "Fe2O3", "FeO",
        "MnO", "MgO", "CaO",
        "Na2O", "K2O",
        "P2O5", "Cr2O3", "NiO", "CoO", "H2O", "SO3",
    ]

    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Title: {title if title else name}\n")

        written = set()

        # Composition
        for ox in preferred:
            if ox in oxide_comp and pd.notna(oxide_comp[ox]):
                f.write(f"Initial Composition: {ox} {float(oxide_comp[ox]):.4f}\n")
                written.add(ox)

        for ox, val in oxide_comp.items():
            if ox not in written and pd.notna(val):
                f.write(f"Initial Composition: {ox} {float(val):.4f}\n")

        # Run conditions
        f.write(f"Initial Temperature: {float(start_T_C):.1f}\n")
        f.write(f"Final Temperature: {float(end_T_C):.1f}\n")
        f.write(f"Increment Temperature: {float(step_T_C):.3f}\n")
        f.write(f"Initial Pressure: {float(pressure_bar):.2f}\n")
        f.write(f"Final Pressure: {float(pressure_bar):.2f}\n")
        f.write("Increment Pressure: 0.0\n")

        # Optional fO2 control
        if log_fo2_path is not None:
            path_str = str(log_fo2_path).strip()
            if path_str and path_str.lower() != "none":
                f.write(f"Log fO2 Path: {path_str}\n")

                if log_fo2_delta is not None and not math.isnan(float(log_fo2_delta)):
                    f.write(f"Log fO2 Offset: {float(log_fo2_delta):.3f}\n")
                    
        # Output both aMelts and GUI-style output files:
        f.write("Output: both\n")


def write_settings_file(path: Path) -> None:
    """
    Write fixed alphaMELTS settings file.

    This file is intentionally minimal and static for the current workflow.
    Run-specific settings are written to the .melts file instead.
    """

    lines = [
        "ALPHAMELTS_CALC_MODE MELTS",
        "ALPHAMELTS_MODE isobaric",
        "ALPHAMELTS_CELSIUS_OUTPUT true",
        "ALPHAMELTS_SAVE_ALL true",
        "",
    ]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
        
def write_batch_file_0(path: Path, melts_filename: str) -> None:
    """
    Write batch file for runs with no specified solidus temperature.

    Sequence:
        - read input file
        - equilibrate at current temperature
        - run from scratch
        - finish
    """

    lines = [
        # Read input file
        "1",
        melts_filename,
        # Equilibrate at current temperature
        "3",
        "1",
        # Run starting from scratch, infinite iterations
        "4",
        "1",
        "0",
        # Finish
        "x",
    ]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
        
def write_batch_file_solidus(
    path: Path,
    melts_filename: str,
    solidus_T_C: float,
    finish_T_C: float,
    retain_buffer_below_solidus: bool = False,
) -> None:
    """
    Write a batch file for a run with a specified solidus temperature.

    Liquid is suppressed below the solidus. The oxygen-fugacity buffer is
    switched off unless retain_buffer_below_solidus is True.
    """

    lines = [
        # Read input file
        "1",
        melts_filename,

        # Equilibrate at the initial temperature
        "3",
        "1",

        # Change finish temperature to the solidus
        "2",
        "2",
        f"{solidus_T_C:.0f}",
        "x",

        # Run from scratch to the solidus
        "4",
        "1",
        "0",

        # Suppress liquid
        "9",
        "liquid",
        "1",
        "x",
        "x",

        # Equilibrate
        "3",

        # Change finish temperature to the final temperature
        "2",
        "2",
        f"{finish_T_C:.0f}",
        "x",
    ]

    if not retain_buffer_below_solidus:
        lines.extend([
            # Turn off the oxygen-fugacity buffer
            "5",
            "0",
            "x",
        ])

    lines.extend([
        # Continue the run, appending to the output files
        "4",
        "0",
        "0",

        # Finish
        "x",
    ])

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

def run_alphamelts_case_wsl(
    paths: dict[str, str],
    *,
    show_output: bool = True,
) -> int:
    """
    Run alphaMELTS via WSL from a Windows Python session.

    Assumes
    -------
    - Python is running on Windows
    - WSL is installed and available via the `wsl` command
    - `run-alphamelts.command` is available inside WSL
    """

    import os
    import shlex
    import shutil

    run_folder_win = Path(paths["run_folder"]).resolve()

    melts_filename = Path(paths["melts_file"]).name
    settings_filename = Path(paths["settings_file"]).name
    batch_filename = Path(paths["batch_file"]).name
    output_folder_name = Path(paths["output_folder"]).name

    args = ["run-alphamelts.command", "-f", settings_filename,
            "-m", melts_filename, "-p", output_folder_name, "-b", batch_filename]
    if os.name == "nt":
        if not shutil.which("wsl"):
            raise RuntimeError("WSL is required to run alphaMELTS on Windows.")
        run_folder_wsl = windows_path_to_wsl(run_folder_win)
        shell_cmd = "cd " + shlex.quote(run_folder_wsl) + " && " + shlex.join(args)
        cmd = ["wsl", "bash", "-lc", shell_cmd]
    else:
        if not shutil.which(args[0]):
            raise RuntimeError("run-alphamelts.command was not found on PATH.")
        cmd = args

    print()
    print("Running alphaMELTS in:", run_folder_win)
    print()

    process = subprocess.Popen(
        cmd,
        cwd=run_folder_win,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    if show_output and process.stdout is not None:
        for line in process.stdout:
            print(line, end="")

    return_code = process.wait()

    print()
    print(f"alphaMELTS finished with return code {return_code}")

    return return_code

def windows_path_to_wsl(path: Path) -> str:
    """
    Convert a Windows path to the corresponding WSL path.

    Example
    -------
    C:\\Users\\Kevin\\project\\file.txt
    -> /mnt/c/Users/Kevin/project/file.txt
    """
    path = Path(path).resolve()
    p = PureWindowsPath(path)

    drive = p.drive.rstrip(":").lower()
    parts = list(p.parts[1:])  # skip "C:\\"

    return "/mnt/" + drive + "/" + "/".join(parts)
