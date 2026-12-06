# -*- coding: utf-8 -*-
"""
aMelts_phase_endmember_df.py

Parse phase and endmember information from an alphaMELTS `melts.out` file.

This version preserves phase identity and returns a readable wide-form dataframe
with one row per:

    temperature + phase

The endmember mole percentages for that phase are spread across separate
columns. Only the endmember columns relevant to a given phase are populated;
other endmember columns are left as NaN so the table remains easy to inspect.

Phase names are always given a per-temperature occurrence suffix. For example,
the first clinopyroxene block at a given temperature is `clinopyroxene1`; if a
second clinopyroxene block occurs at the same temperature it is
`clinopyroxene2`. The occurrence count resets at each new temperature block.

Expected default path:

    p02_data/raw/aMelts/<sample>_<buffer>/output/melts.out
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from p01_config.file_paths import ROOT


# Sections in melts.out that are not solid mineral phases to retain.
EXCLUDED_PHASE_NAMES = {
    "liquid",
    "fluid",
    "water",
    "total",
    "total solids",
    "system",
    "oxygen",
}


_RE_T = re.compile(r"^T\s*=\s*([-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?)\s*\(C\)")
_RE_MASS = re.compile(r"mass\s*=\s*([-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?)\s*\(gm\)")
_RE_FLOAT = re.compile(r"[-+]?\d*\.\d+(?:[Ee][-+]?\d+)?|[-+]?\d+(?:[Ee][-+]?\d+)?")


def get_aMelts_melts_out_path(sample: str, buffer: str) -> Path:
    """Return the expected alphaMELTS melts.out path for a sample and buffer."""
    run_name = f"{sample}_{buffer}"
    melts_out_path = (
        ROOT
        / "p02_data"
        / "raw"
        / "aMelts"
        / run_name
        / "output"
        / "melts.out"
    )

    if not melts_out_path.exists():
        raise FileNotFoundError(
            "Could not find melts.out at:\n"
            f"{melts_out_path}\n\n"
            "Check that sample and buffer match the folder name in "
            "p02_data/raw/aMelts."
        )

    return melts_out_path


def _normalise_name(name: str) -> str:
    """Convert a phase/endmember name to a consistent dataframe column name."""
    name = name.strip().lower()
    name = name.replace("'''", "3")
    name = name.replace("''", "2")
    name = re.sub(r"[^a-z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name


def _is_excluded_phase(phase_name: str) -> bool:
    """Return True for non-solid/mineral sections that should not be retained."""
    phase_name_l = phase_name.strip().lower()
    if phase_name_l in EXCLUDED_PHASE_NAMES:
        return True
    if phase_name_l.startswith("total"):
        return True
    return False


def _line_has_phase_mass(line: str) -> bool:
    """Identify phase block lines containing a phase mass in grams."""
    return " mass = " in line and "(gm)" in line


def _phase_name_from_mass_line(line: str) -> str:
    """Extract the phase name from a phase mass line."""
    return line.split("mass =", 1)[0].strip()


def _mass_from_line(line: str) -> float | None:
    """Extract mass in grams from a phase mass line."""
    match = _RE_MASS.search(line)
    if match is None:
        return None
    return float(match.group(1))


def _parse_endmember_table(
    lines: list[str],
    start_idx: int,
) -> tuple[dict[str, float] | None, int]:
    """
    Parse an endmember table following a mineral phase block.

    Common alphaMELTS pattern:

        phase mass line
        formula line
        G/H/S/V/Cp line
        endmember-name line
        endmember-value line

    Returns
    -------
    endmember_dict, next_idx
        endmember_dict is None if no endmember table is found.
        next_idx is the line index to continue parsing from.
    """
    i = start_idx

    while i < len(lines):
        line = lines[i].rstrip("\n")
        stripped = line.strip()

        if stripped == "":
            i += 1
            continue

        # Stop if the next temperature or phase block has begun.
        if stripped.startswith("T =") or _line_has_phase_mass(line):
            return None, i

        # Skip formula and thermodynamic lines.
        if stripped.startswith("G =") or " G = " in line:
            i += 1
            continue
        if stripped.startswith("("):
            i += 1
            continue
        if re.match(r"^[A-Z][A-Za-z0-9'\.\-\+\(\)]+$", stripped):
            i += 1
            continue

        # Candidate endmember header: words/names followed by matching floats.
        names = stripped.split()
        if not names:
            i += 1
            continue

        if i + 1 >= len(lines):
            return None, i + 1

        value_line = lines[i + 1].strip()
        value_matches = _RE_FLOAT.findall(value_line)

        if len(value_matches) == len(names) and len(names) > 0:
            values = [float(v) for v in value_matches]
            return dict(zip(names, values)), i + 2

        i += 1

    return None, i




def get_default_endmember_props_path() -> Path:
    """Return the default RegTPP endmember properties workbook path."""
    return ROOT / "p01_config" / "endmember_props.xlsx"


def _read_endmember_gfw_lookup(endmember_props_path: str | Path) -> dict[str, float]:
    """
    Read endmember gram formula weights from endmember_props.xlsx.

    The workbook is expected to contain columns named `End Member, i` and `gfw`.
    Names are normalised with `_normalise_name()` so that Excel names such as
    `Co-olivine` match dataframe columns such as `co_olivine`.
    """
    endmember_props_path = Path(endmember_props_path)

    if not endmember_props_path.exists():
        raise FileNotFoundError(
            "Could not find endmember_props.xlsx at:\n"
            f"{endmember_props_path}"
        )

    props_df = pd.read_excel(endmember_props_path)

    required_cols = {"End Member, i", "gfw"}
    missing_cols = required_cols.difference(props_df.columns)
    if missing_cols:
        raise ValueError(
            "endmember_props.xlsx is missing required column(s): "
            f"{sorted(missing_cols)}"
        )

    gfw_lookup: dict[str, float] = {}
    duplicate_names: list[str] = []

    for _, row in props_df.iterrows():
        endmember_name = row["End Member, i"]
        gfw = row["gfw"]

        if pd.isna(endmember_name) or pd.isna(gfw):
            continue

        key = _normalise_name(str(endmember_name))
        gfw_float = float(gfw)

        if key in gfw_lookup and not pd.isna(gfw_lookup[key]):
            duplicate_names.append(str(endmember_name))

        gfw_lookup[key] = gfw_float

    if duplicate_names:
        print("\nWARNING: Duplicate normalised endmember names in endmember_props.xlsx:")
        for name in sorted(set(duplicate_names)):
            print(f"  - {name}")
        print("The last occurrence in the workbook was used.\n")

    return gfw_lookup


def _print_missing_gfw_summary(
    phase_endmember_df: pd.DataFrame,
    missing_endmember_cols: list[str],
) -> None:
    """
    Print a compact summary of endmembers needed by the parsed dataframe but
    missing from endmember_props.xlsx.
    """
    if not missing_endmember_cols:
        print("\nNo missing endmember gfw values were needed.\n")
        return

    print("\nMissing endmember gfw values needed for phase_mean_gfw:")
    for col in missing_endmember_cols:
        used = phase_endmember_df.loc[
            phase_endmember_df[col].notna() & (phase_endmember_df[col] != 0.0),
            ["T_C", "phase_name", col],
        ].copy()

        if used.empty:
            continue

        mol_values = sorted(used[col].dropna().unique())
        mol_values_text = ", ".join(f"{v:g}" for v in mol_values[:20])
        if len(mol_values) > 20:
            mol_values_text += ", ..."

        min_row = used.loc[used[col].idxmin()]
        max_row = used.loc[used[col].idxmax()]
        abs_row = used.loc[used[col].abs().idxmax()]
        print(
            f"  - {col}: n_rows={len(used)}, "
            f"min_mol_pct={min_row[col]:g}, "
            f"max_mol_pct={max_row[col]:g}, "
            f"max_abs_mol_pct={abs_row[col]:g} "
            f"at T_C={abs_row['T_C']:g}, phase={abs_row['phase_name']}; "
            f"mol_pct_values=[{mol_values_text}]"
        )
    print()


def _add_phase_mean_gfw(
    phase_endmember_df: pd.DataFrame,
    *,
    gfw_lookup: dict[str, float],
    endmember_cols: list[str],
    print_missing_gfw: bool = True,
) -> pd.DataFrame:
    """
    Add phase_mean_gfw from endmember mol% and gfw values.

    If a row needs one or more endmembers that are missing from the gfw lookup,
    `phase_mean_gfw` is set to NaN for that row and the missing endmember names
    are recorded in `phase_gfw_missing_endmembers`.
    """
    df = phase_endmember_df.copy()

    missing_endmember_cols = [
        col for col in endmember_cols
        if col not in gfw_lookup
        and df[col].notna().any()
        and (df[col].fillna(0.0) != 0.0).any()
    ]

    phase_mean_gfw_values: list[float] = []
    missing_by_row: list[str] = []

    for _, row in df.iterrows():
        mean_gfw = 0.0
        row_missing: list[str] = []
        row_has_endmembers = False

        for col in endmember_cols:
            mol_pct = row[col]
            if pd.isna(mol_pct) or mol_pct == 0.0:
                continue

            row_has_endmembers = True

            gfw = gfw_lookup.get(col)
            if gfw is None or pd.isna(gfw):
                row_missing.append(col)
                continue

            mean_gfw += float(mol_pct) / 100.0 * float(gfw)

        if row_missing:
            phase_mean_gfw_values.append(float("nan"))
            missing_by_row.append(", ".join(row_missing))
        elif row_has_endmembers:
            phase_mean_gfw_values.append(mean_gfw)
            missing_by_row.append("")
        else:
            phase_mean_gfw_values.append(float("nan"))
            missing_by_row.append("")

    df["phase_mean_gfw"] = phase_mean_gfw_values
    df["phase_gfw_missing_endmembers"] = missing_by_row

    if print_missing_gfw:
        _print_missing_gfw_summary(df, missing_endmember_cols)

    return df

def read_aMelts_phase_endmember_df(
    sample: str,
    buffer: str,
    *,
    include_pure_phases: bool = True,
    melts_out_path: str | Path | None = None,
    normalise_endmember_columns: bool = True,
    keep_raw_phase_name: bool = True,
    endmember_props_path: str | Path | None = None,
    calculate_phase_mean_gfw: bool = True,
    print_missing_gfw: bool = True,
) -> pd.DataFrame:
    """
    Parse alphaMELTS phase/endmember data into a wide-form dataframe.

    Parameters
    ----------
    sample : str
        Simulant/sample name used in the aMELTS folder name.
    buffer : str
        Oxygen buffer name used in the aMELTS folder name, e.g. "FMQ", "IW".
    include_pure_phases : bool, default True
        If True, phases without an endmember table are represented as pure
        phases with a 100 mol% column named after the phase. If False, those
        phases are skipped.
    melts_out_path : str or pathlib.Path, optional
        Direct path to melts.out. Useful for testing. If omitted, the path is
        built from sample and buffer.
    normalise_endmember_columns : bool, default True
        If True, endmember columns are dataframe-friendly names such as
        `forsterite`. If False, the raw alphaMELTS endmember names are used.
    keep_raw_phase_name : bool, default True
        If True, keep the numbered raw phase name in `phase_name` and add
        numbered `phase_name_norm`. If False, use the numbered normalised name
        in `phase_name`. In both cases, `phase_name_base` and
        `phase_occurrence` are retained.
    endmember_props_path : str or pathlib.Path, optional
        Path to endmember_props.xlsx. If omitted, the default RegTPP path
        `p01_config/endmember_props.xlsx` is used.
    calculate_phase_mean_gfw : bool, default True
        If True, calculate `phase_mean_gfw` from the endmember mol% columns and
        gfw values in endmember_props.xlsx.
    print_missing_gfw : bool, default True
        If True, print a summary of endmembers present in the parsed data but
        missing from endmember_props.xlsx.

    Returns
    -------
    pandas.DataFrame
        Wide-form dataframe with one row per temperature + phase.

        Core columns:
            T_C
            phase_name
            phase_name_base
            phase_occurrence
            phase_name_norm, optional
            phase_mass_g
            phase_has_endmember_table
            phase_mean_gfw, if calculate_phase_mean_gfw is True
            phase_gfw_missing_endmembers, if calculate_phase_mean_gfw is True

        Endmember columns:
            One column per parsed endmember, containing mol% within that phase.
            Values are NaN where an endmember is not part of that phase.
    """
    if melts_out_path is None:
        melts_out_path = get_aMelts_melts_out_path(sample, buffer)
    else:
        melts_out_path = Path(melts_out_path)

    with open(melts_out_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    rows: list[dict[str, object]] = []
    current_T_C: float | None = None
    phase_counts: dict[str, int] = {}

    i = 0
    while i < len(lines):
        line = lines[i].rstrip("\n")
        stripped = line.strip()

        T_match = _RE_T.match(stripped)
        if T_match:
            current_T_C = float(T_match.group(1))
            phase_counts = {}
            i += 1
            continue

        if current_T_C is not None and _line_has_phase_mass(line):
            phase_name_raw = _phase_name_from_mass_line(line)
            phase_mass_g = _mass_from_line(line)

            if phase_mass_g is None or _is_excluded_phase(phase_name_raw):
                i += 1
                continue

            phase_name_norm_base = _normalise_name(phase_name_raw)

            # Always suffix each phase name by its occurrence number within the
            # current temperature block. This keeps names stable for plotting:
            # the first clinopyroxene is always clinopyroxene1, even if there
            # is no clinopyroxene2 at that temperature.
            phase_counts[phase_name_norm_base] = phase_counts.get(phase_name_norm_base, 0) + 1
            phase_occurrence = phase_counts[phase_name_norm_base]

            phase_name_raw_numbered = f"{phase_name_raw}{phase_occurrence}"
            phase_name_norm = f"{phase_name_norm_base}{phase_occurrence}"
            phase_name_out = phase_name_raw_numbered if keep_raw_phase_name else phase_name_norm
            has_mole_analysis = "analysis in mole %" in line

            base_row: dict[str, object] = {
                "T_C": current_T_C,
                "phase_name": phase_name_out,
                "phase_name_base": phase_name_raw if keep_raw_phase_name else phase_name_norm_base,
                "phase_occurrence": phase_occurrence,
                "phase_mass_g": phase_mass_g,
                "phase_has_endmember_table": False,
            }
            if keep_raw_phase_name:
                base_row["phase_name_norm"] = phase_name_norm

            if has_mole_analysis:
                endmember_dict, next_i = _parse_endmember_table(lines, i + 1)

                if endmember_dict:
                    row = dict(base_row)
                    row["phase_has_endmember_table"] = True

                    for endmember_name, endmember_mol_pct in endmember_dict.items():
                        col = (
                            _normalise_name(endmember_name)
                            if normalise_endmember_columns
                            else endmember_name
                        )
                        row[col] = endmember_mol_pct

                    rows.append(row)
                    i = next_i
                    continue

            if include_pure_phases:
                row = dict(base_row)
                col = phase_name_norm_base if normalise_endmember_columns else phase_name_raw
                row[col] = 100.0
                rows.append(row)

        i += 1

    phase_endmember_df = pd.DataFrame(rows)

    if phase_endmember_df.empty:
        raise ValueError(
            "No phase/endmember data were parsed from melts.out. Check the file "
            "format and confirm that mineral sections contain phase mass lines."
        )

    # Identify the endmember columns before adding any calculated outputs.
    meta_cols = ["T_C", "phase_name", "phase_name_base", "phase_occurrence"]
    if "phase_name_norm" in phase_endmember_df.columns:
        meta_cols.append("phase_name_norm")
    meta_cols += ["phase_mass_g", "phase_has_endmember_table"]

    endmember_cols = sorted(c for c in phase_endmember_df.columns if c not in meta_cols)

    if calculate_phase_mean_gfw:
        if endmember_props_path is None:
            endmember_props_path = get_default_endmember_props_path()

        gfw_lookup = _read_endmember_gfw_lookup(endmember_props_path)
        phase_endmember_df = _add_phase_mean_gfw(
            phase_endmember_df,
            gfw_lookup=gfw_lookup,
            endmember_cols=endmember_cols,
            print_missing_gfw=print_missing_gfw,
        )

    calculated_cols = [
        c for c in ["phase_mean_gfw", "phase_gfw_missing_endmembers"]
        if c in phase_endmember_df.columns
    ]

    # Put metadata columns first, then calculated phase properties, followed by
    # endmember columns in alphabetical order.
    phase_endmember_df = phase_endmember_df[meta_cols + calculated_cols + endmember_cols]

    phase_endmember_df = phase_endmember_df.sort_values(
        ["T_C", "phase_name_base", "phase_occurrence"]
    ).reset_index(drop=True)

    return phase_endmember_df

def get_bulk_endmember_df(
    phase_endmember_df: pd.DataFrame,
    *,
    print_warnings: bool = True,
) -> pd.DataFrame:
    """
    Convert phase-level endmember mol% into bulk-solid endmember mol%.

    Expects the dataframe returned by read_aMelts_phase_endmember_df().
    The output is written to bulk_endmember_df.csv in the same folder used by
    read_aMelts_phase_endmember_df().
    """
    required_cols = {"T_C", "phase_name", "phase_mass_g", "phase_mean_gfw"}
    missing_required = required_cols.difference(phase_endmember_df.columns)
    if missing_required:
        raise ValueError(
            "phase_endmember_df is missing required column(s): "
            f"{sorted(missing_required)}"
        )

    meta_cols = {
        "T_C",
        "phase_name",
        "phase_name_base",
        "phase_occurrence",
        "phase_name_norm",
        "phase_mass_g",
        "phase_has_endmember_table",
        "phase_mean_gfw",
        "phase_gfw_missing_endmembers",
    }

    endmember_cols = [
        c for c in phase_endmember_df.columns
        if c not in meta_cols
    ]

    if not endmember_cols:
        raise ValueError("No endmember mol% columns were found.")

    df = phase_endmember_df.copy()

    bad_mask = (
        df["phase_mean_gfw"].isna()
        | (df["phase_mean_gfw"] <= 0.0)
        | df["phase_mass_g"].isna()
        | (df["phase_mass_g"] <= 0.0)
    )

    if print_warnings and bad_mask.any():
        print("\nWARNING: Skipping phase rows with missing/non-positive mass or gfw:")
        print(
            df.loc[
                bad_mask,
                ["T_C", "phase_name", "phase_mass_g", "phase_mean_gfw"],
            ].to_string(index=False)
        )

    df = df.loc[~bad_mask].copy()

    if df.empty:
        raise ValueError("No valid phase rows remain.")

    df["phase_moles"] = df["phase_mass_g"] / df["phase_mean_gfw"]

    rows = []

    for T_C, g in df.groupby("T_C", sort=True):
        row = {
            "T_C": float(T_C),
            "bulk_solid_mass_g": float(g["phase_mass_g"].sum()),
            "bulk_solid_phase_moles": float(g["phase_moles"].sum()),
            "n_phases_used": int(len(g)),
        }

        endmember_moles = {}

        for col in endmember_cols:
            endmember_moles[col] = float(
                (g["phase_moles"] * g[col].fillna(0.0) / 100.0).sum()
            )

        total_endmember_moles = sum(endmember_moles.values())
        row["bulk_endmember_moles_sum"] = float(total_endmember_moles)

        for col in endmember_cols:
            if total_endmember_moles == 0.0:
                row[col] = float("nan")
            else:
                row[col] = endmember_moles[col] / total_endmember_moles * 100.0

        rows.append(row)

    bulk_endmember_df = pd.DataFrame(rows)

    diagnostic_cols = [
        "T_C",
        "bulk_solid_mass_g",
        "bulk_solid_phase_moles",
        "bulk_endmember_moles_sum",
        "n_phases_used",
    ]

    endmember_cols_out = sorted(
        c for c in endmember_cols
        if c in bulk_endmember_df.columns
        and bulk_endmember_df[c].notna().any()
        and (bulk_endmember_df[c].fillna(0.0) != 0.0).any()
    )

    bulk_endmember_df = bulk_endmember_df[
        diagnostic_cols + endmember_cols_out
    ].sort_values("T_C").reset_index(drop=True)

    return bulk_endmember_df


if __name__ == "__main__":
    # Simple development test. Edit these as needed.
    sample = "LMS-1"
    buffer = "FMQ"

    phase_endm_df = read_aMelts_phase_endmember_df(sample, buffer)
    print(phase_endm_df.head(30))
    print(phase_endm_df.tail(30))
    
    bulk_endm_df = get_bulk_endmember_df(phase_endm_df)
    print(bulk_endm_df.head(30))
    print(bulk_endm_df.tail(30))

    out_path = Path("p07_runs/260517_RegTPP_main/outputs") / f"{sample}_{buffer}_phase_endmember_df.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    phase_endm_df.to_csv(out_path, index=False)
    print(f"\nWrote: {out_path}")
    
    out_path = Path("p07_runs/260517_RegTPP_main/outputs") / f"{sample}_{buffer}_bulk_endmember_df.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bulk_endm_df.to_csv(out_path, index=False)
    print(f"\nWrote: {out_path}")
