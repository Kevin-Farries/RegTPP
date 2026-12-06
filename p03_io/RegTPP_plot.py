# -*- coding: utf-8 -*-
"""
RegTPP-specific plotting helpers.

Designed to plot one simulant/run at a time from an already-built dataframe.

Expected dataframe format
-------------------------
Either:

1. Temperature as index:
       index name = "Temperature" or "T_C"

or

2. Temperature as a column:
       "Temperature" or "T_C"

Phase columns should be wide-form columns, e.g.
    liquid1, olivine1, clinopyroxene1, plagioclase1, glass, etc.

Optional:
    direction column with values "heating" and "cooling"
"""

from pathlib import Path
import math
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D


FAMILY_COLOURS = {
    "liquid": "black",
    "glass": "tab:gray",
    "clinopyroxene": "tab:blue",
    "orthopyroxene": "tab:cyan",
    "olivine": "tab:green",
    "plagioclase": "tab:olive",      
    "metal_oxide": "tab:purple",
    "alkali_feldspar": "tab:orange",
}

REGTPP_COLOUR_CYCLE = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # green
    "#56B4E9",  # sky blue
    "#CC79A7",  # purple
    "#F0E442",  # yellow
    "#999999",  # grey
    "#000000",  # black
]

LIQUID_GLASS_Y_MAX = 105
LIQUID_GLASS_Y_TICKS = [0, 20, 40, 60, 80, 100]
PHASE_Y_MAX = 105
PHASE_Y_TICKS = [0, 20, 40, 60, 80, 100]

INSTANCE_LINESTYLES = {
    1: "-",
    2: "--",
    3: ":",
    4: "-.",
    5: (0, (5, 1)),
    6: (0, (3, 1, 1, 1)),
}


def RegTPP_plot_phase(
    phase_df: pd.DataFrame,
    title: str | None = None,
    temperature_col: str | None = None,
    direction_col: str = "direction",
    plot_mode: str = "auto",
    invert_x: bool = False,
    figsize: tuple = (12, 5),
    save_path=None,
    show: bool = True,
    legend_bottom: float = 0.10,
    legend_y: float = 0.02,
    legend_ncol: int = 5,
):
    """
    Plot phase data for one simulant/run.

    Parameters
    ----------
    phase_df : pd.DataFrame
        Wide dataframe containing temperature and phase columns.
    title : str | None
        Optional figure title.
    temperature_col : str | None
        Temperature column. If None, tries "T_C", then "Temperature",
        otherwise uses dataframe index.
    direction_col : str
        Column used to split heating/cooling if present.
    plot_mode : str
        "auto", "single", or "heating_cooling".
    invert_x : bool
        If True, invert temperature axis.
    figsize : tuple
        Figure size.
    save_path : str or Path | None
        Optional output path.
    show : bool
        If True, call plt.show().
    legend_bottom : float
        Bottom reserved space for legend/tight_layout.
        Smaller values reduce the gap to the legend.
    legend_y : float
        Legend vertical anchor in figure coordinates.
        Smaller values move legend lower.
    legend_ncol : int
        Maximum number of legend columns.

    Returns
    -------
    fig, axes
    """

    df = _prepare_phase_df(
        phase_df=phase_df,
        temperature_col=temperature_col,
    )

    phase_cols = get_phase_cols(df, direction_col=direction_col)
    style_map = build_phase_style_map(phase_cols)

    if plot_mode == "auto":
        if direction_col in df.columns:
            dirs = set(df[direction_col].dropna().astype(str).str.lower())
            if {"heating", "cooling"}.issubset(dirs):
                plot_mode = "heating_cooling"
            else:
                plot_mode = "single"
        else:
            plot_mode = "single"

    if plot_mode == "heating_cooling":
        fig, axes = _plot_heating_cooling(
            df=df,
            phase_cols=phase_cols,
            style_map=style_map,
            direction_col=direction_col,
            title=title,
            invert_x=invert_x,
            figsize=figsize,
            legend_bottom=legend_bottom,
            legend_y=legend_y,
            legend_ncol=legend_ncol,
        )

    elif plot_mode == "single":
        fig, axes = _plot_single(
            df=df,
            phase_cols=phase_cols,
            style_map=style_map,
            title=title,
            invert_x=invert_x,
            figsize=figsize,
            legend_bottom=legend_bottom,
            legend_y=legend_y,
            legend_ncol=legend_ncol,
        )

    else:
        raise ValueError("plot_mode must be 'auto', 'single', or 'heating_cooling'.")

    if save_path is not None:
        save_path = Path(save_path)
        fig.savefig(save_path, dpi=300)

    if show:
        plt.show()

    return fig, axes


def RegTPP_plot_endmembers(
    endmember_df: pd.DataFrame,
    title: str | None = None,
    temperature_col: str | None = None,
    direction_col: str = "direction",
    plot_mode: str = "auto",
    invert_x: bool = False,
    figsize: tuple = (12, 5),
    save_path=None,
    show: bool = True,
    legend_bottom: float = 0.10,
    legend_y: float = 0.02,
    legend_ncol: int = 5,
):
    """
    Plot RegTPP bulk solid endmembers with liquid/glass on the right axis.
    """

    return RegTPP_plot_phase(
        phase_df=endmember_df,
        title=title,
        temperature_col=temperature_col,
        direction_col=direction_col,
        plot_mode=plot_mode,
        invert_x=invert_x,
        figsize=figsize,
        save_path=save_path,
        show=show,
        legend_bottom=legend_bottom,
        legend_y=legend_y,
        legend_ncol=legend_ncol,
    )


def RegTPP_plot_property(
    df: pd.DataFrame,
    y_cols_left: list[str],
    y_cols_right: list[str] | None = None,
    title: str | None = None,
    ylabel_left: str = "Value",
    ylabel_right: str = "Value",
    temperature_col: str = "T_C",
    direction_col: str = "direction",
    figsize: tuple = (8, 5),
    save_path=None,
    show: bool = True,
    legend_bottom: float = 0.25,
    legend_y: float = 0.015,
    legend_ncol: int = 4,
    plot_order: list[str] | None = None,
):
    """
    General RegTPP property plot.

    Expected dataframe format:
        T_C, direction, property columns...

    Produces two panels:
        heating | cooling

    Left axis:
        y_cols_left

    Right axis:
        y_cols_right
    """

    df = df.copy()

    if temperature_col not in df.columns:
        if df.index.name == temperature_col:
            df = df.reset_index()
        else:
            raise KeyError(f"{temperature_col!r} not found in dataframe.")

    if direction_col not in df.columns:
        raise KeyError(f"{direction_col!r} not found in dataframe.")

    y_cols_left = [] if y_cols_left is None else y_cols_left    
    y_cols_right = [] if y_cols_right is None else y_cols_right
    plot_order = [] if plot_order is None else plot_order
    
    left_cols = apply_plot_order(y_cols_left, plot_order)
    right_cols = apply_plot_order(y_cols_right, plot_order)
    
    all_cols = left_cols + right_cols

    colour_cycle = REGTPP_COLOUR_CYCLE
    
    colour_map = {
        col: colour_cycle[i % len(colour_cycle)]
        for i, col in enumerate(all_cols)
    }
        
    df[temperature_col] = pd.to_numeric(df[temperature_col], errors="coerce")
    df = df.dropna(subset=[temperature_col]).copy()

    fig, axes_left = plt.subplots(
        1,
        2,
        figsize=figsize,
        sharey=True,
    )

    axes_right = [
        axes_left[0].twinx(),
        axes_left[1].twinx(),
    ]
    
    axes_right[0].sharey(axes_right[1])

    direction_lower = df[direction_col].astype(str).str.lower()

    branch_dfs = {
        "Heating": df[direction_lower == "heating"].copy(),
        "Cooling": df[direction_lower == "cooling"].copy(),
    }

    for i, (branch_name, branch_df) in enumerate(branch_dfs.items()):

        ax_left = axes_left[i]
        ax_right = axes_right[i]

        if branch_df.empty:
            ax_left.set_title(branch_name)
            ax_left.set_xlabel("Temperature (°C)")
            ax_left.grid(True, alpha=0.3)
            continue

        branch_df = branch_df.sort_values(temperature_col)

        for col in left_cols:
            if col in branch_df.columns:
                ax_left.plot(
                    branch_df[temperature_col],
                    pd.to_numeric(branch_df[col], errors="coerce"),
                    label=col,
                    linewidth=2,
                    color=colour_map[col],
                )

        for col in right_cols:
            if col in branch_df.columns:
                ax_right.plot(
                    branch_df[temperature_col],
                    pd.to_numeric(branch_df[col], errors="coerce"),
                    label=col,
                    linestyle="--",
                    linewidth=1.8,
                    color=colour_map[col],
                )

        ax_left.set_title(branch_name)
        ax_left.set_xlabel("Temperature (°C)")
        ax_left.grid(True, alpha=0.3)

    # Cooling shown high -> low, matching phase plot behaviour.
    axes_left[1].invert_xaxis()

    axes_left[0].set_ylabel(ylabel_left)
    
    if right_cols:
        axes_right[0].set_ylabel("")
        axes_right[0].tick_params(axis="y", labelright=False)
        axes_right[1].set_ylabel(ylabel_right)
    else:
        # No true secondary quantity: the outer right axis is configured
        # after layout so that it exactly mirrors the final primary scale.
        axes_right[0].set_visible(False)
        axes_right[1].set_ylabel(ylabel_left)
        axes_right[1].tick_params(axis="y", labelright=True)

    if title is not None:
        fig.suptitle(title)

    handles = []
    labels = []
    for ax in list(axes_left) + list(axes_right):
        h, l = ax.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(l)

    unique = dict(zip(labels, handles))

    if unique:
        fig.legend(
            unique.values(),
            unique.keys(),
            loc="lower center",
            ncol=min(legend_ncol, len(unique)),
            frameon=False,
            bbox_to_anchor=(0.5, legend_y),
        )

    fig.tight_layout(rect=[0, legend_bottom, 1, 0.95])

    # Finalise Matplotlib's automatic ticks before fixing the scales.
    fig.canvas.draw()

    # Use one tick set across the heating and cooling primary axes, with
    # 5% clear space beyond the outer labelled ticks.
    left_ticks, left_limits = _apply_five_percent_tick_margin(axes_left)

    if right_cols:
        # A genuine secondary quantity has its own independently scaled
        # ticks, but receives the same 5% visual margin.
        _apply_five_percent_tick_margin(axes_right)
    else:
        # Mirror both tick values and limits. Set ticks first because
        # Matplotlib's set_yticks() may otherwise expand the limits.
        _set_axis_ticks_and_limits(
            axes_right[1],
            left_ticks,
            left_limits,
        )
        
    conductivity_cols = {"kg_WmK", "kr_WmK", "ks_WmK", "keff_WmK"}

    if conductivity_cols.intersection(left_cols):
        _apply_shared_log_scale(axes_left)

        if not right_cols:
            axes_right[1].set_yscale("log")
            axes_right[1].set_ylim(axes_left[1].get_ylim())

    # Ensure the saved/displayed result uses the final fixed scales.
    fig.canvas.draw()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig, axes_left


def RegTPP_plot_summary(
    phase_df: pd.DataFrame,
    density_df: pd.DataFrame,
    viscosity_df: pd.DataFrame,
    thermal_df: pd.DataFrame,
    heat_capacity_df: pd.DataFrame,
    enthalpy_df: pd.DataFrame,
    contact_angle_df: pd.DataFrame,
    title: str | None = None,
    temperature_col: str = "T_C",
    direction_col: str = "direction",
    figsize: tuple = (8.27, 11.69),
    save_path=None,
    show: bool = True,
):
    """
    Plot the principal RegTPP outputs on one portrait A4 summary sheet.

    Each of the seven rows has a heating panel, a cooling panel and a
    dedicated legend column on the right. Legends therefore remain outside
    the plotting areas.

    The function returns ``(fig, axes)``.
    """

    datasets = [
        phase_df,
        density_df,
        viscosity_df,
        thermal_df,
        heat_capacity_df,
        enthalpy_df,
        contact_angle_df,
    ]
    for name, df in zip(
        [
            "phase_df",
            "density_df",
            "viscosity_df",
            "thermal_df",
            "heat_capacity_df",
            "enthalpy_df",
            "contact_angle_df",
        ],
        datasets,
    ):
        missing = {
            temperature_col,
            direction_col,
        }.difference(df.columns)
        if missing:
            raise KeyError(f"{name} is missing columns: {sorted(missing)}")

    branches = (("heating", "Heating"), ("cooling", "Cooling"))
    row_specs = [
        {
            "kind": "phase",
            "df": phase_df,
            "ylabel": "Phase mass\n(%)",
        },
        {
            "kind": "property",
            "df": density_df,
            "left": ["rho_bulk_g_cm3", "rho_dense_solid_g_cm3"],
            "right": ["rho_rel"],
            "ylabel": "Density\n(g cm$^{-3}$)",
            "right_ylabel": "Relative\ndensity",
            "labels": {
                "rho_bulk_g_cm3": "Bulk",
                "rho_dense_solid_g_cm3": "Dense solid",
                "rho_rel": "Relative density",
            },
        },
        {
            "kind": "property",
            "df": viscosity_df,
            "left": ["l_visc_logPas", "eta_sus_logPas"],
            "right": ["phi_s_dense"],
            "ylabel": "log$_{10}$ viscosity\n(Pa s)",
            "right_ylabel": "Crystalline\nmass fraction",
            "labels": {
                "l_visc_logPas": "Liquid",
                "eta_sus_logPas": "Suspension",
                "phi_s_dense": "Crystalline fraction",
            },
        },
        {
            "kind": "property",
            "df": thermal_df,
            "left": ["kg_WmK", "kr_WmK", "k_condensed_WmK", "keff_WmK"],
            "right": [],
            "yscale": "log",
            "ylabel": "Thermal conductivity\n(W m$^{-1}$ K$^{-1}$)",
            "labels": {
                "kg_WmK": "Gas",
                "kr_WmK": "Radiation",
                "k_condensed_WmK": "Condensed",
                "keff_WmK": "Effective",
            },
        },
        {
            "kind": "property",
            "df": heat_capacity_df,
            "left": [
                "Cp_bulk_sensible_J_gK",
                "Cp_mineral_J_gK",
                "Cp_glass_J_gK",
                "Cp_liquid_J_gK",
            ],
            "right": [],
            "ylabel": "Heat capacity\n(J g$^{-1}$ K$^{-1}$)",
            "labels": {
                "Cp_bulk_sensible_J_gK": "Bulk",
                "Cp_mineral_J_gK": "Mineral",
                "Cp_glass_J_gK": "Glass",
                "Cp_liquid_J_gK": "Liquid",
            },
        },
        {
            "kind": "property",
            "df": enthalpy_df,
            "left": ["H_RegTPP_J_g", "H_aMelts_shifted_J_g"],
            "right": [],
            "ylabel": "Enthalpy\n(J g$^{-1}$)",
            "labels": {
                "H_RegTPP_J_g": "RegTPP",
                "H_aMelts_shifted_J_g": "aMELTS shifted",
            },
        },
        {
            "kind": "property",
            "df": contact_angle_df,
            "left": ["contact_angle_deg"],
            "right": [],
            "ylabel": "Contact angle\n" + r"($^\circ$)",
            "labels": {"contact_angle_deg": "Predicted"},
        },
    ]

    phase_prepared = _prepare_phase_df(
        phase_df,
        temperature_col=temperature_col,
    )
    phase_cols = get_phase_cols(
        phase_prepared,
        direction_col=direction_col,
    )
    phase_styles = build_phase_style_map(phase_cols)
    phase_solid_cols, phase_liquid_cols = _split_solid_liquid_cols(
        phase_cols,
        phase_styles,
    )

    phase_handles = [
        Line2D(
            [0],
            [0],
            color=phase_styles[col]["colour"],
            linestyle=phase_styles[col]["linestyle"],
            linewidth=1.4,
            label=str(col).replace("_", " "),
        )
        for col in phase_cols
    ]

    def plot_summary(specs):
        n_rows = len(specs)
        fig = plt.figure(figsize=figsize, constrained_layout=False)
        grid = fig.add_gridspec(
            n_rows,
            3,
            width_ratios=(1.0, 1.0, 0.45),
            left=0.105,
            right=0.975,
            bottom=0.055,
            top=0.935,
            hspace=0.20,
            wspace=0.28,
        )
        axes = np.empty((n_rows, 2), dtype=object)
        legend_axes = []
        right_axes = {}

        for row_i, spec in enumerate(specs):
            row_left_axes = [
                fig.add_subplot(grid[row_i, 0]),
                fig.add_subplot(grid[row_i, 1]),
            ]
            axes[row_i, :] = row_left_axes
            legend_ax = fig.add_subplot(grid[row_i, 2])
            legend_ax.axis("off")
            legend_axes.append(legend_ax)

            if spec["kind"] == "phase":
                row_phase_right_axes = []

                for col_i, (branch_key, branch_title) in enumerate(branches):
                    ax = row_left_axes[col_i]
                    ax_liquid = ax.twinx()
                    row_phase_right_axes.append(ax_liquid)
                    right_axes[(row_i, col_i)] = ax_liquid

                    branch = phase_prepared[
                        phase_prepared[direction_col]
                        .astype(str).str.lower() == branch_key
                    ]
                    _plot_phase_cols_on_ax(
                        ax, branch, phase_solid_cols, phase_styles
                    )
                    _plot_phase_cols_on_ax(
                        ax_liquid,
                        branch,
                        phase_liquid_cols,
                        phase_styles,
                    )
                    ax.set_title(
                        branch_title, fontsize=10, fontweight="bold"
                    )

                # Select the solid/endmember scale from both branches.
                _apply_phase_axis_margin(row_left_axes)

                # Keep liquid/glass independent on its physical percentage
                # scale, with 5% headroom above the 100% tick.
                for ax_liquid in row_phase_right_axes:
                    _set_axis_ticks_and_limits(
                        ax_liquid,
                        LIQUID_GLASS_Y_TICKS,
                        (0, LIQUID_GLASS_Y_MAX),
                    )

                row_phase_right_axes[0].tick_params(
                    axis="y", labelright=False
                )
                row_phase_right_axes[0].set_ylabel("")
                row_phase_right_axes[1].set_ylabel(
                    "Liquid / glass\n(%)",
                    fontsize=7,
                )
                row_left_axes[0].set_ylabel(spec["ylabel"])
                if phase_handles:
                    legend_ax.legend(
                        handles=phase_handles,
                        loc="center left",
                        bbox_to_anchor=(0.0, 0.5),
                        fontsize=7,
                        frameon=False,
                        ncol=1,
                        handlelength=1.8,
                        borderaxespad=0.0,
                    )
            else:
                colour_map = {
                    col: REGTPP_COLOUR_CYCLE[
                        i % len(REGTPP_COLOUR_CYCLE)
                    ]
                    for i, col in enumerate(
                        spec["left"] + spec["right"]
                    )
                }
                row_right_axes = []

                for col_i, (branch_key, branch_title) in enumerate(branches):
                    ax = row_left_axes[col_i]
                    data = spec["df"].copy()
                    data[temperature_col] = pd.to_numeric(
                        data[temperature_col], errors="coerce"
                    )
                    mask = (
                        data[direction_col].astype(str).str.lower()
                        == branch_key
                    )
                    branch = (
                        data.loc[mask]
                        .dropna(subset=[temperature_col])
                        .sort_values(temperature_col)
                    )

                    for name in spec["left"]:
                        if name not in branch.columns:
                            continue
                        ax.plot(
                            branch[temperature_col],
                            pd.to_numeric(
                                branch[name], errors="coerce"
                            ),
                            color=colour_map[name],
                            linewidth=1.25,
                            label=spec["labels"].get(name, name),
                        )

                    if spec["right"]:
                        ax_r = ax.twinx()
                        row_right_axes.append(ax_r)
                        right_axes[(row_i, col_i)] = ax_r
                        for name in spec["right"]:
                            if name not in branch.columns:
                                continue
                            ax_r.plot(
                                branch[temperature_col],
                                pd.to_numeric(
                                    branch[name], errors="coerce"
                                ),
                                color=colour_map[name],
                                linewidth=1.15,
                                linestyle="--",
                                label=spec["labels"].get(name, name),
                            )

                    if row_i == 0:
                        ax.set_title(
                            branch_title, fontsize=10, fontweight="bold"
                        )

                row_left_axes[0].set_ylabel(spec["ylabel"])
                _synchronise_summary_axes(row_left_axes)
                
                if spec.get("yscale") == "log":
                    _apply_shared_log_scale(row_left_axes)

                if row_right_axes:
                    _synchronise_summary_axes(row_right_axes)
                    row_right_axes[0].tick_params(
                        axis="y", labelright=False
                    )
                    row_right_axes[0].set_ylabel("")
                    row_right_axes[1].set_ylabel(
                        spec["right_ylabel"], fontsize=7
                    )
                else:
                    ax_r = row_left_axes[1].twinx()
                    ax_r.set_yscale(row_left_axes[1].get_yscale())
                    right_axes[(row_i, 1)] = ax_r
                    _set_axis_ticks_and_limits(
                        ax_r,
                        row_left_axes[1].get_yticks(),
                        row_left_axes[1].get_ylim(),
                    )

                handles = []
                labels = []
                for legend_source in row_left_axes + row_right_axes:
                    h, lab = legend_source.get_legend_handles_labels()
                    handles.extend(h)
                    labels.extend(lab)
                unique = dict(zip(labels, handles))
                if unique:
                    legend_ax.legend(
                        unique.values(),
                        unique.keys(),
                        loc="center left",
                        bbox_to_anchor=(0.0, 0.5),
                        fontsize=7,
                        frameon=False,
                        ncol=1,
                        handlelength=1.8,
                        borderaxespad=0.0,
                    )

            for col_i, ax in enumerate(row_left_axes):
                ax.grid(True, alpha=0.22, linewidth=0.5)
                ax.tick_params(axis="both", labelsize=7)
                if row_i < n_rows - 1:
                    ax.tick_params(axis="x", labelbottom=False)
                if col_i == 1:
                    ax.invert_xaxis()

        for ax_r in right_axes.values():
            ax_r.tick_params(axis="y", labelsize=7)

        axes[-1, 0].set_xlabel("Temperature (°C)")
        axes[-1, 1].set_xlabel("Temperature (°C)")

        page_title = title if title else "RegTPP summary"
        fig.suptitle(page_title, fontsize=12, fontweight="bold", y=0.985)
        fig.canvas.draw()
        return fig, axes, legend_axes

    fig, axes, _ = plot_summary(row_specs)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)

    if show:
        plt.show()

    return fig, axes


def _synchronise_summary_axes(axes):
    """Give a pair of summary axes common ticks and a 5% tick margin."""

    finite_values = []
    for ax in axes:
        for line in ax.get_lines():
            values = np.asarray(line.get_ydata(), dtype=float)
            finite_values.extend(values[np.isfinite(values)])

    if not finite_values:
        return

    y_min = float(np.min(finite_values))
    y_max = float(np.max(finite_values))
    if y_min == y_max:
        delta = max(abs(y_min) * 0.05, 1.0)
        y_min -= delta
        y_max += delta

    locator_axis = axes[0]
    locator_axis.set_ylim(y_min, y_max)
    locator_axis.figure.canvas.draw()
    ticks = np.asarray(locator_axis.get_yticks(), dtype=float)
    ticks = ticks[np.isfinite(ticks)]
    if len(ticks) < 2:
        ticks = np.asarray([y_min, y_max], dtype=float)

    tick_span = ticks[-1] - ticks[0]
    margin = 0.05 * tick_span if tick_span > 0 else 1.0
    limits = (ticks[0] - margin, ticks[-1] + margin)
    for ax in axes:
        _set_axis_ticks_and_limits(ax, ticks, limits)


def _set_axis_ticks_and_limits(ax, ticks, limits):
    """
    Apply ticks and limits without allowing set_yticks() to alter the limits.
    """

    ax.set_yticks(ticks)
    ax.set_ylim(limits)


def _apply_five_percent_tick_margin(axes):
    """
    Give linked y-axes common ticks and 5% space beyond the outer ticks.

    The returned ticks and limits can be reused by a mirrored outer axis.
    """

    if len(axes) == 0:
        raise ValueError("At least one axis is required.")

    ticks = sorted({
        float(tick)
        for tick in axes[-1].get_yticks()
        if math.isfinite(float(tick))
    })

    if len(ticks) < 2:
        y_min, y_max = axes[-1].get_ylim()
        ticks = [float(y_min), float(y_max)]

    tick_min = ticks[0]
    tick_max = ticks[-1]
    tick_span = tick_max - tick_min

    if not math.isfinite(tick_span) or tick_span <= 0:
        tick_span = max(abs(tick_min), 1.0)

    margin = 0.05 * tick_span
    limits = (tick_min - margin, tick_max + margin)

    for ax in axes:
        _set_axis_ticks_and_limits(ax, ticks, limits)

    return ticks, limits


def _apply_phase_axis_margin(axes):
    """
    Scale solid-phase/endmember axes independently of liquid/glass.

    Linked heating and cooling solid axes receive the same scale. The upper
    limit is 5% above the highest labelled tick, while zero remains the
    physical lower bound.
    """

    finite_values = []

    for ax in axes:
        for line in ax.get_lines():
            values = np.asarray(line.get_ydata(), dtype=float)
            finite_values.extend(values[np.isfinite(values)])

    if not finite_values:
        return [], (0, 1)

    data_max = max(float(np.max(finite_values)), 0.0)

    if data_max <= 0:
        ticks = np.asarray([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    else:
        locator = plt.MaxNLocator(nbins=5, min_n_ticks=3)
        ticks = np.asarray(locator.tick_values(0, data_max), dtype=float)
        ticks = ticks[
            np.isfinite(ticks)
            & (ticks >= 0)
            & (ticks <= 100)
        ]

        if len(ticks) < 2:
            ticks = np.asarray([0.0, data_max])

    tick_max = float(ticks[-1])
    limits = (0.0, 1.05 * tick_max)

    for ax in axes:
        _set_axis_ticks_and_limits(ax, ticks, limits)

    return ticks, limits


def _prepare_phase_df(
    phase_df: pd.DataFrame,
    temperature_col: str | None = None,
) -> pd.DataFrame:
    """
    Return dataframe indexed by temperature.
    """

    df = phase_df.copy()

    if temperature_col is None:
        if "T_C" in df.columns:
            temperature_col = "T_C"
        elif "Temperature" in df.columns:
            temperature_col = "Temperature"

    if temperature_col is not None:
        if temperature_col not in df.columns:
            raise KeyError(f"temperature_col not found: {temperature_col}")

        df[temperature_col] = pd.to_numeric(df[temperature_col], errors="coerce")
        df = df.dropna(subset=[temperature_col]).copy()
        df = df.set_index(temperature_col)

    else:
        df.index = pd.to_numeric(df.index, errors="coerce")
        df = df[df.index.notna()].copy()

    df = df.sort_index()
    df.index.name = "T_C"

    return df


def get_phase_cols(
    df: pd.DataFrame,
    direction_col: str = "direction",
) -> list[str]:
    """
    Return likely phase columns.
    """

    non_phase_cols = {
        "index",
        "Pressure",
        "Temperature",
        "T_C",
        direction_col,
        "path_stage",
        "stage",
        "sample",
        "buffer",
        "run_ID",
        "phase_source",
        "cooling_regime",
        "is_quenched",
        "T_aMelts_min_C",
        "T_quench_C",
    }
    
    phase_cols = []
    
    for col in df.columns:
        if col in non_phase_cols:
            continue
    
        if pd.api.types.is_bool_dtype(df[col]):
            continue
    
        if pd.api.types.is_numeric_dtype(df[col]):
            y = pd.to_numeric(df[col], errors="coerce")
    
            if y.notna().sum() == 0:
                continue
    
            if (y.fillna(0.0) == 0.0).all():
                continue
    
            phase_cols.append(col)
    
    return phase_cols


def _split_solid_liquid_cols(phase_cols, style_map):
    liquid_cols = [
        col for col in phase_cols
        if style_map[col]["family"] in ["liquid", "glass"]
    ]

    solid_cols = [
        col for col in phase_cols
        if col not in liquid_cols
    ]

    return solid_cols, liquid_cols


def _plot_single(
    df,
    phase_cols,
    style_map,
    title=None,
    invert_x=False,
    figsize=(12, 5),
    legend_bottom=0.10,
    legend_y=0.02,
    legend_ncol=5,
):
    fig, ax_solid = plt.subplots(figsize=figsize)
    ax_liquid = ax_solid.twinx()

    solid_cols, liquid_cols = _split_solid_liquid_cols(phase_cols, style_map)

    _plot_phase_cols_on_ax(ax_solid, df, solid_cols, style_map)
    _plot_phase_cols_on_ax(ax_liquid, df, liquid_cols, style_map)

    ax_solid.set_xlabel("Temperature (°C)")
    ax_solid.set_ylabel("Solid phases / endmembers (%)")
    ax_liquid.set_ylabel("Liquid / glass (%)")

    ax_solid.grid(True, alpha=0.3)
    ax_solid.set_ylim(bottom = 0)
    ax_liquid.set_ylim(0, LIQUID_GLASS_Y_MAX)
    ax_liquid.set_yticks(LIQUID_GLASS_Y_TICKS)

    if invert_x:
        ax_solid.invert_xaxis()

    if title is not None:
        ax_solid.set_title(title)

    _add_phase_legend(
        fig=fig,
        phase_cols=phase_cols,
        style_map=style_map,
        legend_y=legend_y,
        legend_ncol=legend_ncol,
    )

    fig.tight_layout(rect=[0, legend_bottom, 1, 1])
    fig.canvas.draw()

    # Apply the general 5% tick margin to the left (solid/endmember) axis.
    _apply_phase_axis_margin([ax_solid])

    # Retain 0% as the physical baseline and 100% as the highest labelled
    # liquid/glass tick, with 5% headroom above it.
    _set_axis_ticks_and_limits(
        ax_liquid,
        LIQUID_GLASS_Y_TICKS,
        (0, LIQUID_GLASS_Y_MAX),
    )
    fig.canvas.draw()

    return fig, (ax_solid, ax_liquid)


def _plot_heating_cooling(
    df,
    phase_cols,
    style_map,
    direction_col="direction",
    title=None,
    invert_x=False,
    figsize=(12, 5),
    legend_bottom=0.10,
    legend_y=0.02,
    legend_ncol=5,
):
    fig, axes_solid = plt.subplots(
        1,
        2,
        figsize=figsize,
        sharey=True,
    )

    axes_liquid = [
        axes_solid[0].twinx(),
        axes_solid[1].twinx(),
    ]

    solid_cols, liquid_cols = _split_solid_liquid_cols(
        phase_cols,
        style_map,
    )

    direction_lower = df[direction_col].astype(str).str.lower()

    heating_df = df[direction_lower == "heating"].copy()
    cooling_df = df[direction_lower == "cooling"].copy()

    _plot_phase_cols_on_ax(axes_solid[0], heating_df, solid_cols, style_map)
    _plot_phase_cols_on_ax(axes_liquid[0], heating_df, liquid_cols, style_map)

    _plot_phase_cols_on_ax(axes_solid[1], cooling_df, solid_cols, style_map)
    _plot_phase_cols_on_ax(axes_liquid[1], cooling_df, liquid_cols, style_map)

    axes_solid[0].set_title("Heating")
    axes_solid[1].set_title("Cooling")

    # Heating axis
    axes_solid[0].set_xlabel("Temperature (°C)")
    axes_solid[0].grid(True, alpha=0.3)
    axes_solid[0].set_ylim(bottom=0)
    
    # Cooling axis
    axes_solid[1].set_xlabel("Temperature (°C)")
    axes_solid[1].grid(True, alpha=0.3)
    axes_solid[1].set_ylim(bottom=0)
    
    # Cooling always shown high -> low
    axes_solid[1].invert_xaxis()
    
    # Optional global inversion
    if invert_x:
        axes_solid[0].invert_xaxis()

    axes_solid[0].set_ylabel("Solid phases / endmembers (%)")

    for ax_liquid in axes_liquid:
        ax_liquid.set_ylim(0, LIQUID_GLASS_Y_MAX)
        ax_liquid.set_yticks(LIQUID_GLASS_Y_TICKS)

    axes_liquid[0].set_ylabel("")
    axes_liquid[0].tick_params(axis="y", labelright=False)

    axes_liquid[1].set_ylabel("Liquid / glass (%)")

    if title is not None:
        fig.suptitle(title)

    _add_phase_legend(
        fig=fig,
        phase_cols=phase_cols,
        style_map=style_map,
        legend_y=legend_y,
        legend_ncol=legend_ncol,
    )

    fig.tight_layout(rect=[0, legend_bottom, 1, 0.95])
    fig.canvas.draw()

    # Heating and cooling share exactly the same left-axis ticks, limits and
    # 5% margin, so labels cannot be displaced from their tick positions.
    _apply_phase_axis_margin(axes_solid)

    # Explicitly synchronise both liquid/glass axes. Ticks are assigned before
    # limits because Matplotlib's set_yticks() can otherwise expand the limits.
    for ax_liquid in axes_liquid:
        _set_axis_ticks_and_limits(
            ax_liquid,
            LIQUID_GLASS_Y_TICKS,
            (0, LIQUID_GLASS_Y_MAX),
        )

    fig.canvas.draw()

    return fig, axes_solid


def _plot_phase_cols_on_ax(
    ax,
    df,
    phase_cols,
    style_map,
):
    """
    Plot phase columns on one axis.
    """

    for phase in phase_cols:
        if phase not in df.columns:
            continue

        y = pd.to_numeric(df[phase], errors="coerce")

        if y.notna().sum() == 0:
            continue

        ax.plot(
            df.index,
            y,
            color=style_map[phase]["colour"],
            linestyle=style_map[phase]["linestyle"],
            linewidth=1.25,
        )
        
def _apply_shared_log_scale(axes):
    positive_values = []

    for ax in axes:
        for line in ax.get_lines():
            y = np.asarray(line.get_ydata(), dtype=float)
            valid = np.isfinite(y) & (y > 0)
            positive_values.extend(y[valid])
            line.set_ydata(np.where(valid, y, np.nan))

        ax.set_yscale("log")

    if not positive_values:
        return

    lo = float(np.min(positive_values))
    hi = float(np.max(positive_values))

    # Margin measured in logarithmic space.
    margin = max(0.05 * np.log10(hi / lo), 0.05)
    limits = (lo / 10**margin, hi * 10**margin)

    for ax in axes:
        ax.set_ylim(1e-5, max(limits[1], 1e-4))


def _add_phase_legend(
    fig,
    phase_cols,
    style_map,
    legend_y=0.02,
    legend_ncol=5,
):
    """
    Add shared figure legend.
    """

    handles, labels = _make_phase_legend_handles(
        phases=phase_cols,
        style_map=style_map,
    )

    if not handles:
        return

    ncol = min(legend_ncol, len(labels))

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=ncol,
        frameon=False,
        bbox_to_anchor=(0.5, legend_y),
    )


def _make_phase_legend_handles(
    phases: list[str],
    style_map: dict[str, dict],
):
    """
    Create legend handles for phase columns.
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


def build_phase_style_map(
    phase_cols: list[str],
) -> dict[str, dict]:
    """
    Build plotting style map for phase/endmember columns.

    Liquid and glass keep reserved styles.
    All other columns cycle through colour + linestyle combinations.
    """

    cycle_colours = get_unreserved_colours()
    cycle_linestyles = list(INSTANCE_LINESTYLES.values())

    style_map = {}
    solid_i = 0

    for phase in phase_cols:
        base_name, instance_num = split_phase_name(phase)
        family = get_phase_family(base_name)

        # Keep recognised phase families visually stable.
        # This makes RT_plagioclase and plagioclase use the same colour, etc.
        if family in FAMILY_COLOURS:
            colour = FAMILY_COLOURS[family]
            linestyle = get_phase_linestyle(instance_num)
        else:
            colour = cycle_colours[solid_i % len(cycle_colours)]
            linestyle = cycle_linestyles[
                (solid_i // len(cycle_colours)) % len(cycle_linestyles)
            ]
            solid_i += 1

        style_map[phase] = {
            "family": family,
            "colour": colour,
            "linestyle": linestyle,
        }

    return style_map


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
    Map phase/endmember name to plotting family.
    """

    name = str(base_name).strip().lower()

    if "liquid" in name:
        return "liquid"

    if "glass" in name:
        return "glass"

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
        or "alkali_feldspar" in name
        or "k-feldspar" in name
        or "k_feldspar" in name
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
    Get linestyle for phase instance number.
    """

    if instance_num is None:
        return "-"

    return INSTANCE_LINESTYLES.get(instance_num, "-")


def get_unreserved_colours() -> list[str]:
    """
    Return matplotlib default colours excluding reserved family colours.
    """

    def to_hex(c):
        return mcolors.to_hex(c)

    all_colours = all_colours = REGTPP_COLOUR_CYCLE
    all_colours_hex = [to_hex(c) for c in all_colours]

    reserved_colours = set(to_hex(c) for c in FAMILY_COLOURS.values())

    colours = [
        c for c, c_hex in zip(all_colours, all_colours_hex)
        if c_hex not in reserved_colours
    ]

    if len(colours) == 0:
        colours = all_colours.copy()

    return colours


def apply_plot_order(cols, plot_order):
    if plot_order is None:
        return cols

    return sorted(
        cols,
        key=lambda c: plot_order.index(c)
        if c in plot_order else -1,
    )


if __name__ == "__main__":

    # Minimal synthetic test
    import numpy as np

    df_test = pd.DataFrame({
        "T_C": np.linspace(25, 1600, 20),
        "liquid1": np.linspace(0, 100, 20),
        "olivine1": np.linspace(20, 0, 20),
        "clinopyroxene1": np.linspace(30, 5, 20),
        "plagioclase1": np.linspace(40, 0, 20),
        "glass": np.linspace(10, 0, 20),
    })

    RegTPP_plot_phase(
        df_test,
        title="Synthetic RegTPP phase plot",
        legend_bottom=0.08,
        legend_y=0.015,
    )
