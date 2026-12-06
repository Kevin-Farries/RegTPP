# -*- coding: utf-8 -*-
"""
Plot phase masses from alphaMELTS Phase_mass_tbl.txt against temperature.

Intended use
------------
Reads one or more alphaMELTS Phase_mass_tbl.txt files and plots phase masses
against temperature.

Major phase families are given fixed colours so plots are consistent across
different runs / simulants:

    liquid           -> black
    clinopyroxene    -> blue
    orthopyroxene    -> cyan
    olivine          -> green
    plagioclase      -> red
    metal oxides     -> purple
    K-feldspar       -> orange

If multiple instances of the same phase occur, for example:
    clinopyroxene1
    clinopyroxene2

they are plotted with the same colour but different line styles.

Any phases not assigned to one of the above families are still plotted, using
colours that do not clash with the reserved family colours.

Inputs
------
exp_ID : str, Path, or list-like
    Experimental_ID(s) for data of interest used to find file and in title

Optional inputs
---------------
invert_x : bool
    If True, high temperature is shown on the left
figsize : tuple
    Figure size for a single-plot figure. Multi-plot figures use the same
    per-panel size and scale the full figure accordingly.
show_title : bool
    Optional show exp_ID as subplot title
save_path : str or Path | None
    If given:
    - single plot: save to this path
    - multiple plots: save one file per figure using suffixed names
show : bool
    If True, show the figure(s)

Returns
-------
If exp_ID is a single ID:
    fig, ax, df_plot

If exp_ID is a list-like:
    figs, axes_by_fig, df_plot_dict

Notes
-----
Assumes:
- first line is a title line, e.g. "Phase Masses:"
- second line contains headers
- remaining lines are whitespace-delimited numeric data
"""

# Imports
# -------
from pathlib import Path
import re
import math
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D


# Paths and constants
# -------------------
HERE = Path(__file__).resolve().parents[1]


FAMILY_COLOURS = {
    "liquid": "black",
    "clinopyroxene": "tab:blue",
    "orthopyroxene": "tab:cyan",
    "olivine": "tab:green",
    "plagioclase": "tab:olive",
    "metal_oxide": "tab:purple",
    "alkali_feldspar": "tab:orange",
}

INSTANCE_LINESTYLES = {
    1: "-",
    2: "--",
    3: ":",
    4: "-.",
    5: (0, (5, 1)),
    6: (0, (3, 1, 1, 1)),
}


# Orchestrators
# -------------

def plot_aMelts_phase_masses(
    exp_ID,
    invert_x: bool = True,
    figsize: tuple = (10, 6),
    show_title: bool = True,
    save_path=None,
    show: bool = True,
):
    """
    Read alphaMELTS phase masses and plot against temperature.

    Parameters
    ----------
    exp_ID : str, Path, or list-like
        name(s) of data of interest
    invert_x : bool
        If True, show cooling with high T on the left
    figsize : tuple
        Figure size for a single subplot
    show_title : bool
        Optional show exp_ID as title
    save_path : str or Path | None
        Optional save path
    show : bool
        If True, display the figure(s)

    Returns
    -------
    If one exp_ID:
        fig, ax, df_plot

    If multiple exp_IDs:
        figs, axes_by_fig, df_plot_dict
    """

    exp_IDs, single_input = normalise_exp_ID_input(exp_ID)

    df_plot_dict = {}
    for one_exp_ID in exp_IDs:
        path = (
            HERE
            / "p02_data"
            / "raw"
            / "aMelts"
            / one_exp_ID
            / "output"
            / "Phase_mass_tbl.txt"
        )

        df = read_aMelts_phase_mass_tbl(path)
        df_plot_dict[one_exp_ID] = phase_mass_df_for_plotting(df)

    style_map = build_global_phase_style_map(df_plot_dict)

    if single_input:
        one_exp_ID = exp_IDs[0]

        fig, ax = _plot1_phase_mass_df(
            df_plot=df_plot_dict[one_exp_ID],
            exp_ID=one_exp_ID,
            style_map=style_map,
            invert_x=invert_x,
            figsize=figsize,
            show_title=show_title,
            save_path=save_path,
            show=show,
        )

        return fig, ax, df_plot_dict[one_exp_ID]

    figs, axes_by_fig = _plotn_phase_mass_df(
        df_plot_dict=df_plot_dict,
        exp_IDs=exp_IDs,
        style_map=style_map,
        invert_x=invert_x,
        figsize=figsize,
        show_title=show_title,
        save_path=save_path,
        show=show,
    )

    return figs, axes_by_fig, df_plot_dict


# Read and reshape
# ----------------

def read_aMelts_phase_mass_tbl(path) -> pd.DataFrame:
    """
    Read alphaMELTS Phase_mass_tbl.txt into a dataframe.

    Parameters
    ----------
    path : str or Path
        Path to Phase_mass_tbl.txt

    Returns
    -------
    pd.DataFrame
        Raw phase mass dataframe
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    if len(lines) < 3:
        raise ValueError(
            "File must contain at least a title, header, and one data row."
        )

    header = lines[1].strip().split()
    data_lines = lines[2:]

    rows = []
    for line in data_lines:
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) != len(header):
            continue

        rows.append(parts)

    if not rows:
        raise ValueError("No valid data rows found in file.")

    df = pd.DataFrame(rows, columns=header)

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Temperature"]).copy()

    if "index" in df.columns:
        df["index"] = pd.to_numeric(df["index"], errors="coerce")
        df = df.set_index("index")
        df.index.name = "index"

    return df


def phase_mass_df_for_plotting(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert raw alphaMELTS phase mass table to plotting dataframe.

    Output format
    -------------
    index   : Temperature
    columns : phase names
    values  : phase mass

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe from read_aMelts_phase_mass_tbl

    Returns
    -------
    pd.DataFrame
        Wide dataframe for plotting
    """

    phase_cols = get_phase_cols(df)

    df_plot = df[["Temperature"] + phase_cols].copy()
    df_plot = df_plot.sort_values("Temperature")
    df_plot = df_plot.groupby("Temperature", as_index=False).mean()
    df_plot = df_plot.set_index("Temperature")

    df_plot.index.name = "Temperature"
    df_plot.columns.name = "phase"

    return df_plot


# Phase classification
# --------------------

def get_phase_cols(df: pd.DataFrame) -> list[str]:
    """
    Return phase columns only.
    """

    non_phase_cols = ["index", "Pressure", "Temperature"]

    return [col for col in df.columns if col not in non_phase_cols]


def split_phase_name(phase: str) -> tuple[str, int | None]:
    """
    Split phase name into base name and instance number.

    Example
    -------
    clinopyroxene2 -> ("clinopyroxene", 2)
    """

    match = re.match(r"^(.*?)(\d+)$", str(phase))

    if match:
        return match.group(1), int(match.group(2))

    return str(phase), None


def get_phase_family(base_name: str) -> str:
    """
    Map alphaMELTS phase name to plotting family.
    """

    name = str(base_name).strip().lower()

    if "liquid" in name:
        return "liquid"

    if "clinopyroxene" in name or name.startswith("cpx"):
        return "clinopyroxene"

    if "orthopyroxene" in name or name.startswith("opx"):
        return "orthopyroxene"

    if "pyroxene" in name:
        return "clinopyroxene"

    if "olivine" in name:
        return "olivine"

    if "plagioclase" in name:
        return "plagioclase"

    if (
        "alkali-feldspar" in name
        or "k-feldspar" in name
        or "potassium feldspar" in name
        or "orthoclase" in name
        or "microcline" in name
        or "sanidine" in name
    ):
        return "alkali_feldspar"

    if (
        "spinel" in name
        or "oxide" in name
        or "alloy" in name
        or "ilmenite" in name
        or "magnetite" in name
        or "hematite" in name
        or "chromite" in name
    ):
        return "metal_oxide"

    return "minor"


def get_phase_linestyle(instance_num: int | None):
    """
    Get linestyle for a phase instance number.
    """

    if instance_num is None:
        return "-"

    return INSTANCE_LINESTYLES.get(instance_num, "-")


def get_unreserved_colours() -> list[str]:
    """
    Return matplotlib default cycle colours excluding those already reserved
    for major phase families.
    """

    def to_hex(c):
        return mcolors.to_hex(c)

    all_colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    all_colours_hex = [to_hex(c) for c in all_colours]

    reserved_colours = set(to_hex(c) for c in FAMILY_COLOURS.values())

    colours = [
        c for c, c_hex in zip(all_colours, all_colours_hex)
        if c_hex not in reserved_colours
    ]

    if len(colours) == 0:
        colours = all_colours.copy()

    return colours


def build_phase_style_map(
    df_plot: pd.DataFrame,
) -> dict[str, dict]:
    """
    Build plotting style map for all phase columns in one dataframe.
    """

    minor_colours = get_unreserved_colours()
    minor_i = 0

    style_map = {}

    for phase in df_plot.columns:
        base_name, instance_num = split_phase_name(phase)
        family = get_phase_family(base_name)

        if family in FAMILY_COLOURS:
            colour = FAMILY_COLOURS[family]
        else:
            colour = minor_colours[minor_i % len(minor_colours)]
            minor_i += 1

        style_map[phase] = {
            "family": family,
            "colour": colour,
            "linestyle": get_phase_linestyle(instance_num),
        }

    return style_map


def build_global_phase_style_map(
    df_plot_dict: dict[str, pd.DataFrame],
) -> dict[str, dict]:
    """
    Build one plotting style map across all requested runs.

    This keeps a given phase name consistent across all subplots / figures.
    """

    minor_colours = get_unreserved_colours()
    minor_i = 0

    style_map = {}
    all_phases = []

    for df_plot in df_plot_dict.values():
        for phase in df_plot.columns:
            if phase not in all_phases:
                all_phases.append(phase)

    for phase in all_phases:
        base_name, instance_num = split_phase_name(phase)
        family = get_phase_family(base_name)

        if family in FAMILY_COLOURS:
            colour = FAMILY_COLOURS[family]
        else:
            colour = minor_colours[minor_i % len(minor_colours)]
            minor_i += 1

        style_map[phase] = {
            "family": family,
            "colour": colour,
            "linestyle": get_phase_linestyle(instance_num),
        }

    return style_map


# Plotting helpers
# ----------------

def normalise_exp_ID_input(exp_ID):
    if isinstance(exp_ID, (str, Path)):
        return [str(exp_ID)], True

    exp_IDs = [str(x) for x in exp_ID]
    return exp_IDs, len(exp_IDs) == 1

def get_global_plot_limits(df_plot_dict, exp_IDs, style_map):
    """
    Find global plotting limits across the specified runs.

    Returns
    -------
    dict with:
        T_min, T_max, solid_max
    """

    T_min = None
    T_max = None
    solid_max = 0.0

    for exp_ID in exp_IDs:
        df_plot = df_plot_dict[exp_ID]

        this_T_min = df_plot.index.min()
        this_T_max = df_plot.index.max()

        if T_min is None or this_T_min < T_min:
            T_min = this_T_min
        if T_max is None or this_T_max > T_max:
            T_max = this_T_max

        solid_phases = [
            phase for phase in df_plot.columns
            if style_map[phase]["family"] != "liquid"
        ]

        if solid_phases:
            this_solid_max = df_plot[solid_phases].max().max()
            if pd.notna(this_solid_max) and this_solid_max > solid_max:
                solid_max = this_solid_max

    if solid_max <= 0:
        solid_max = 1.0

    return {
        "T_min": T_min,
        "T_max": T_max,
        "solid_max": solid_max,
    }


def _plot_phase_mass_on_axes(
    ax_solid,
    df_plot: pd.DataFrame,
    exp_ID: str,
    style_map: dict[str, dict],
    invert_x: bool = True,
    limits: dict | None = None,
    show_title: bool = True,
    show_x_label: bool = True,
    show_solid_y_label: bool = True,
    show_liquid_y_label: bool = True,
    show_x_ticklabels: bool = True,
):
    """
    Plot one run on supplied axes.

    Parameters
    ----------
    ax_solid : matplotlib axis
        Primary axis for solid phases
    df_plot : pd.DataFrame
        Plotting dataframe for one run
    exp_ID : str
        Run identifier
    style_map : dict
        Global per-phase style map
    invert_x : bool
        If True, invert temperature axis
    show_title : bool
        If True, show exp_ID on subplot

    Returns
    -------
    ax_solid, ax_liquid, phases_present
    """

    ax_liquid = ax_solid.twinx()

    liquid_phases = [
        phase for phase in df_plot.columns
        if style_map[phase]["family"] == "liquid"
    ]

    solid_phases = [
        phase for phase in df_plot.columns
        if phase not in liquid_phases
    ]

    for phase in solid_phases:
        ax_solid.plot(
            df_plot.index,
            df_plot[phase],
            color=style_map[phase]["colour"],
            linestyle=style_map[phase]["linestyle"],
            linewidth=2,
        )

    for phase in liquid_phases:
        ax_liquid.plot(
            df_plot.index,
            df_plot[phase],
            color=style_map[phase]["colour"],
            linestyle=style_map[phase]["linestyle"],
            linewidth=2,
        )

    if show_x_label:
        ax_solid.set_xlabel("Temperature (°C)")
    else:
        ax_solid.set_xlabel("")

    if show_solid_y_label:
        ax_solid.set_ylabel("Solid phases (wt%)")
    else:
        ax_solid.set_ylabel("")

    if show_liquid_y_label:
        ax_liquid.set_ylabel("Liquid (wt%)")
    else:
        ax_liquid.set_ylabel("")

    if not show_x_ticklabels:
        ax_solid.tick_params(axis="x", labelbottom=False)
        
    # --- Axis scaling ---
    if limits is None:
        if solid_phases:
            max_solid = df_plot[solid_phases].max().max()
            if pd.notna(max_solid) and max_solid > 0:
                ax_solid.set_ylim(0, max_solid * 1.05)

        ax_liquid.set_ylim(0, 100)

    else:
        ax_solid.set_xlim(limits["T_min"], limits["T_max"])
        ax_solid.set_ylim(0, limits["solid_max"] * 1.05)
        ax_liquid.set_ylim(0, 100)

    if invert_x:
        ax_solid.invert_xaxis()

    if show_title:
        ax_solid.set_title(exp_ID)

    phases_present = solid_phases + liquid_phases

    return ax_solid, ax_liquid, phases_present


def _make_phase_legend_handles(
    phases: list[str],
    style_map: dict[str, dict],
):
    """
    Create legend handles for a list of phases.
    """

    handles = []
    labels = []

    for phase in phases:
        if phase not in style_map:
            continue

        handle = Line2D(
            [0],
            [0],
            color=style_map[phase]["colour"],
            linestyle=style_map[phase]["linestyle"],
            linewidth=2,
        )

        handles.append(handle)
        labels.append(phase)

    return handles, labels


def _get_legend_layout(
    labels: list[str],
    max_ncol: int = 5,
    base_bottom_margin: float = 0.08,
    row_height: float = 0.045,
) -> dict:
    """
    Return legend layout settings and the bottom margin needed to avoid
    overlap with bottom-row x-axis labels.

    This is needed because the subplot axes are positioned manually using
    fig.add_axes(), so tight_layout() and subplots_adjust() cannot reliably
    create extra space for the legend after the axes have been created.
    """

    if not labels:
        return {
            "ncol": 1,
            "nrows": 0,
            "bottom_margin": base_bottom_margin,
            "legend_y": 0.025,
        }

    ncol = min(max_ncol, len(labels))
    nrows = math.ceil(len(labels) / ncol)

    bottom_margin = base_bottom_margin + row_height * nrows

    return {
        "ncol": ncol,
        "nrows": nrows,
        "bottom_margin": bottom_margin,
        "legend_y": 0.025,
    }


def _get_rows_for_n(n: int) -> list[int]:
    """
    Return list of number of plots in each row.

    Rules
    -----
    1 -> [1]
    2 -> [1, 1]
    3 -> [1, 1, 1]
    4 -> [2, 2]
    5 -> [2, 2, 1]
    6 -> [2, 2, 2]
    """

    if n == 1:
        return [1]
    if n == 2:
        return [1, 1]
    if n == 3:
        return [1, 1, 1]
    if n == 4:
        return [2, 2]
    if n == 5:
        return [2, 2, 1]
    if n == 6:
        return [2, 2, 2]

    raise ValueError("n must be between 1 and 6.")


def _get_axes_positions_for_n(n: int, bottom_margin: float = 0.18):
    """
    Return subplot metadata for n plots.

    Each item is a dict with:
        pos   : [left, bottom, width, height]
        row   : row index from top
        side  : "left", "right", or "center"
    """

    row_counts = _get_rows_for_n(n)

    left_margin = 0.08
    right_margin = 0.04
    top_margin = 0.06
    wspace = 0.08
    hspace = 0.08

    nrows = len(row_counts)

    usable_width = 1 - left_margin - right_margin
    usable_height = 1 - top_margin - bottom_margin

    cell_w = (usable_width - wspace) / 2
    cell_h = (usable_height - hspace * (nrows - 1)) / nrows

    x_left = left_margin
    x_right = left_margin + cell_w + wspace
    x_center = left_margin + (usable_width - cell_w) / 2

    panel_info = []

    for i_row, n_in_row in enumerate(row_counts):
        bottom = 1 - top_margin - (i_row + 1) * cell_h - i_row * hspace

        if n_in_row == 1:
            panel_info.append({
                "pos": [x_center, bottom, cell_w, cell_h],
                "row": i_row,
                "side": "center",
            })

        elif n_in_row == 2:
            panel_info.append({
                "pos": [x_left, bottom, cell_w, cell_h],
                "row": i_row,
                "side": "left",
            })
            panel_info.append({
                "pos": [x_right, bottom, cell_w, cell_h],
                "row": i_row,
                "side": "right",
            })

        else:
            raise ValueError("Rows may contain only 1 or 2 plots.")

    return panel_info, nrows


def _build_multiplot_figure(
    n_panels: int,
    panel_figsize: tuple,
):
    """
    Create a figure sized so each subplot has approximately the same size
    as the single-plot figure size.
    """

    panel_w, panel_h = panel_figsize
    _, nrows = _get_axes_positions_for_n(n_panels)

    fig_w = panel_w * 2
    fig_h = panel_h * nrows

    fig = plt.figure(figsize=(fig_w, fig_h))
    return fig


def _save_multifig(figs, save_path):
    """
    Save multiple figures with numeric suffixes.

    Example
    -------
    save_path = 'plot.png'
    -> plot_01.png, plot_02.png, ...
    """

    if save_path is None:
        return

    save_path = Path(save_path)

    stem = save_path.stem
    suffix = save_path.suffix if save_path.suffix else ".png"
    parent = save_path.parent

    for i, fig in enumerate(figs, start=1):
        out_path = parent / f"{stem}_{i:02d}{suffix}"
        fig.savefig(out_path, dpi=300)


# Plotting
# --------

def _plot1_phase_mass_df(
    df_plot: pd.DataFrame,
    exp_ID: str,
    style_map: dict[str, dict],
    invert_x: bool = True,
    figsize: tuple = (8, 6),
    show_title: bool = True,
    save_path=None,
    show: bool = True,
):
    """
    Plot one phase-mass dataframe on one figure, with separate axes for
    liquid and solids.
    """

    fig, ax_solid = plt.subplots(figsize=figsize)

    ax_solid, ax_liquid, phases_present = _plot_phase_mass_on_axes(
        ax_solid=ax_solid,
        df_plot=df_plot,
        exp_ID=exp_ID,
        style_map=style_map,
        invert_x=invert_x,
        show_title=show_title,
    )

    handles, labels = _make_phase_legend_handles(phases_present, style_map)

    legend_layout = _get_legend_layout(
        labels,
        max_ncol=4,
        base_bottom_margin=0.08,
        row_height=0.055,
    )

    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=legend_layout["ncol"],
            frameon=False,
            bbox_to_anchor=(0.5, legend_layout["legend_y"]),
        )

    fig.tight_layout(rect=[0, legend_layout["bottom_margin"], 1, 1.0])

    if save_path is not None:
        save_path = Path(save_path)
        fig.savefig(save_path, dpi=300)

    if show:
        plt.show()

    return fig, ax_solid


def _plotn_phase_mass_df(
    df_plot_dict: dict[str, pd.DataFrame],
    exp_IDs: list[str],
    style_map: dict[str, dict],
    invert_x: bool = True,
    figsize: tuple = (10, 6),
    show_title: bool = True,
    save_path=None,
    show: bool = True,
):
    """
    Plot multiple runs over one or more figures.

    Rules
    -----
    Maximum 6 subplots per figure.
    Layouts:
        1 -> [1]
        2 -> [1, 1]
        3 -> [1, 1, 1]
        4 -> [2, 2]
        5 -> [2, 2, 1]
        6 -> [2, 2, 2]
    """

    figs = []
    axes_by_fig = []

    chunks = [
        exp_IDs[i:i + 6]
        for i in range(0, len(exp_IDs), 6)
    ]

    for i_fig, exp_chunk in enumerate(chunks, start=1):
        n_panels = len(exp_chunk)

        fig = _build_multiplot_figure(
            n_panels=n_panels,
            panel_figsize=figsize,
        )

        # --------------------------------------------------
        # Work out legend size before creating manually placed axes.
        # This lets us reserve enough bottom space for the legend.
        # --------------------------------------------------
        phases_in_this_figure = []
        for exp_ID_one in exp_chunk:
            for phase in df_plot_dict[exp_ID_one].columns:
                if phase not in phases_in_this_figure:
                    phases_in_this_figure.append(phase)

        handles, labels = _make_phase_legend_handles(
            phases_in_this_figure,
            style_map,
        )

        legend_layout = _get_legend_layout(
            labels,
            max_ncol=5,
            base_bottom_margin=0.06,
            row_height=0.045,
        )

        panel_info, nrows = _get_axes_positions_for_n(
            n_panels,
            bottom_margin=legend_layout["bottom_margin"],
        )

        # --------------------------------------------------
        # Global limits for all plots in this figure
        # --------------------------------------------------
        limits = get_global_plot_limits(
            df_plot_dict=df_plot_dict,
            exp_IDs=exp_chunk,
            style_map=style_map,
        )

        panel_records = []

        # references used for axis sharing
        x_ref_ax = None
        solid_left_ref = None
        liquid_right_ref = None

        bottom_row = max(info["row"] for info in panel_info)

        for exp_ID_one, info in zip(exp_chunk, panel_info):
            pos = info["pos"]
            row = info["row"]
            side = info["side"]

            ax_solid = fig.add_axes(pos)

            is_bottom_row = (row == bottom_row)
            is_left = (side == "left")
            is_right = (side == "right")
            is_center = (side == "center")

            # Share x across all solid axes
            if x_ref_ax is None:
                x_ref_ax = ax_solid
            else:
                ax_solid.sharex(x_ref_ax)

            # Share solid y across left/center plots
            if is_left or is_center:
                if solid_left_ref is None:
                    solid_left_ref = ax_solid
                else:
                    ax_solid.sharey(solid_left_ref)

            ax_solid, ax_liquid, phases_present = _plot_phase_mass_on_axes(
                ax_solid=ax_solid,
                df_plot=df_plot_dict[exp_ID_one],
                exp_ID=exp_ID_one,
                style_map=style_map,
                invert_x=invert_x,
                show_title=show_title,
                show_x_label=is_bottom_row,
                show_solid_y_label=(is_left or is_center),
                show_liquid_y_label=(is_right or is_center),
                show_x_ticklabels=is_bottom_row,
                limits=limits,
            )

            # Share liquid y across right-column plots
            if is_right:
                if liquid_right_ref is None:
                    liquid_right_ref = ax_liquid
                else:
                    ax_liquid.sharey(liquid_right_ref)

            panel_records.append({
                "ax_solid": ax_solid,
                "ax_liquid": ax_liquid,
                "row": row,
                "side": side,
            })

        if handles:
            fig.legend(
                handles,
                labels,
                loc="lower center",
                ncol=legend_layout["ncol"],
                frameon=False,
                bbox_to_anchor=(0.5, legend_layout["legend_y"]),
            )

        figs.append(fig)
        axes_by_fig.append([rec["ax_solid"] for rec in panel_records])

    if save_path is not None:
        _save_multifig(figs, save_path)

    if show:
        plt.show()

    return figs, axes_by_fig


# Main as test
# ------------

if __name__ == "__main__":

    # --- single run ---
    """
    fig, ax, df_plot = plot_aMelts_phase_masses(
        exp_ID="EAC-1A_FMQ",
        invert_x=True,
        figsize=(8, 6),
        save_path=None,
        show=True,
    )

    print()
    print(df_plot.head())
    """

    # --- multiple runs example ---
    figs, axes_by_fig, df_plot_dict = plot_aMelts_phase_masses(
        exp_ID=[
            "JSC-1A",
        ],
        invert_x=False,
        figsize=(6, 4),
        save_path=None,
        show=True,
    )
    
    