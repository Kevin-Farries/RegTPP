# -*- coding: utf-8 -*-
"""
Full run for a single simulant. Requires aMelts has already been run for
simulant and buffer combination being considered.
This version will also plot endmembers.
"""

# Libraries
# ---------
import sys
from pathlib import Path

import pandas as pd
import numpy as np

# Allow this file to be run directly from p06_workflows as a smoke test.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Imports
# -------
from p03_io.aMelts_plotting import (
    read_aMelts_phase_mass_tbl,
    )
from p03_io.sample_ox_comp_dict import sample_ox_comp_to_dict
from p03_io.sample_m_comp_dict import sample_m_comp_to_dict
from p03_io.RegTPP_plot import RegTPP_plot_phase, RegTPP_plot_property
from p03_io.phase_classification import (
    get_liquid_cols,
    get_phase_cols,
    metadata_columns,
    simplify_phase_columns,
)
from p03_io.aMelts_phase_endmember_df import (
    read_aMelts_phase_endmember_df,
    get_bulk_endmember_df,
    _normalise_name,
)
from p04_preprocessing.major_m_dict_to_endm import major_m_dict_to_endm
from p04_preprocessing.mol_wt_vol_conversions_ox import wt_to_mol
from p04_preprocessing.mol_wt_vol_conversions_m import mol_to_wt_m
from p05_models.Cp_bulk_glass_schreiner import Cp_bulk_glass
from p05_models.Cp_bulk_mineral import mineral_cp_from_wtpct
from p05_models.density_glass_fluegel import fluegel_density
from p05_models.density_mineral import mineral_density_from_wtpct
from p05_models.visc_sus import get_sus_visc
from p05_models.densif_empirical import empirical_densification_outputs
from p01_config.file_paths import REG_COMP_PTH
from p01_config.model_settings import (
    DEFAULT_LIQUID_VISC_MODEL,
    CONTACT_ANGLE_VISCOSITY_COLUMN,
    CONTACT_ANGLE_LOG10_ETA90_LOGPAS,
    CONTACT_ANGLE_B_PER_C,
    CONTACT_ANGLE_THETA_INF_DEG,
)
from p05_models.crst_glass import (
    get_glass_crystallisation_params,
    glass_remaining_fraction,
    )

from p06_workflows.wood_gas_props import get_gas_props
from p06_workflows.wood_particle_props import get_particle_props
from p06_workflows.wood_solid_props import (
    get_solid_props, get_mineral_props, get_glass_props,
)
from p05_models.k_condensed import condensed_conductivity
from p05_models.k_melt import k_melt
from p05_models.k_reg_wood_final import wood_keff_vs_T

# Paths
# -----
ROOT = Path(__file__).resolve().parents[1]

# Constants
# ---------
""""
Broad RT-style phase buckets used for simplified plotting.
Matching is based on lowercase substrings, so suffixes such as
orthopyroxene1, orthopyroxene2, plagioclase1, liquid1, etc. are
automatically included.
"""

# Orchestrators
# -------------

def regTPP_phase(
    sample: str,
    buffer: str,
    T_C: pd.Series,
    T_aMelts_min_C: float | None,
    T_quench_C: float | None,
    make_plot: bool = True,
    plot_path: Path | str | None = None,
    plot_path_simple: Path | str | None = None,
    show_plot: bool = True,
):
    """
    Generate the phase history for one simulant over a heating/cooling path.

    Inputs:
        sample:
            Regolith sample ID.
        buffer:
            Buffer type. Must correspond to an existing aMELTS output folder.
        T_C:
            Full temperature path, usually heating followed by cooling.
        T_aMelts_min_C:
            Minimum temperature at which the aMELTS phase assemblage is judged
            reliable. On heating, RT_* mineralogy is extended up to this
            temperature and aMELTS is used above it. On cooling, the aMELTS
            assemblage at this temperature is held constant below it.
        T_quench_C:
            Temperature at which quenching begins on the cooling branch.
            Below this temperature the phase assemblage is frozen and any
            remaining liquid is converted to quench glass. If None, no quench
            is applied and equilibrium/slow cooling is used throughout.
        make_plot:
            If True, plot the resulting phase dataframe.

    Outputs:
        phase_mass_df:
            Detailed DataFrame containing the full phase history.
        phase_simple_df:
            Simplified DataFrame where detailed aMELTS/RT phase columns are
            grouped into broader RT-style mineral buckets. Unmatched aMELTS
            phases are retained as individual columns for later inspection.
    """

    # Create required paths
    phase_mass_tbl_path = (
        ROOT / "p02_data" / "raw" / "aMelts" /
        f"{sample}_{buffer}" / "output" / "Phase_mass_tbl.txt"
    )

    # Create dataframe of aMELTS phase composition.
    phase_mass_df = read_aMelts_phase_mass_tbl(phase_mass_tbl_path)

    # Interpolate onto T_C.
    # This creates the full heating/cooling path and labels each row as either
    # heating or cooling.
    phase_mass_df = interp_aMelts_phases_to_path(
        phase_mass_df=phase_mass_df,
        T_C=T_C,
        temperature_col="Temperature",
    )

    T_quench_C = validate_T_quench_C(
        T_quench_C=T_quench_C,
        temperature_path_C=T_C,
    )

    # Get RT phase composition.
    # regolith_comp.xlsx is arranged with oxide/mineral names as the index
    # and sample names as columns. Therefore use df[sample], not df.loc[sample].
    df = pd.read_excel(REG_COMP_PTH, index_col="sample")

    if sample not in df.columns:
        raise KeyError(
            f"Sample {sample!r} was not found as a column in {REG_COMP_PTH}. "
            f"Available samples include: {list(df.columns)}"
        )

    RT_min_s = df[sample]
    
    RT_min_dict_raw = {
        "glass": RT_min_s["glass"],
        "olivine": RT_min_s["olivine"],
        "pyroxene": RT_min_s["pyroxene"],
        "plagioclase": RT_min_s["plagioclase"],
        "k_feldspar": RT_min_s["k_feldspar"],
        "oxide_minerals": RT_min_s["oxide_minerals"],
    }
    
    
    #Normalise mineral dictionary
    RT_total = sum(
        float(v)
        for v in RT_min_dict_raw.values()
        if pd.notna(v)
    )
    
    if RT_total <= 0:
        raise ValueError(
            f"RT mineral/glass total for {sample} is not positive."
        )
    
    RT_min_dict = {
        k: float(v) / RT_total * 100.0
        for k, v in RT_min_dict_raw.items()
    }
    
    print(
        f"RT mineral/glass total for {sample}: "
        f"{RT_total:.2f} wt% "
        f"(normalised to 100 wt% for RegTPP)"
    )

    # Find glass crystallisation temperature and range.
    # TODO: replace this proxy with a true glass-phase composition when it is
    # available separately from the bulk sample oxide composition.
    glass_ox_wt_pct = sample_ox_comp_to_dict(
        sample=sample,
        fe_mode="auto_fe",
        normalise=True,
    )

    cryst = get_glass_crystallisation_params(glass_ox_wt_pct)
    T_cryst_C = cryst["T_cryst_C"]
    dT_cryst_C = cryst["dT_cryst_C"]

    print("Glass crystallisation model:")
    print(f"Al2O3 proxy wt%: {cryst['Al2O3_wt_pct']}")
    print(f"T_cryst_C: {T_cryst_C}")
    print(f"dT_cryst_C: {dT_cryst_C}")

    print("Cooling model:")
    print(f"T_aMelts_min_C: {T_aMelts_min_C}")
    print(f"T_quench_C: {T_quench_C}")
    print(
        "Cooling regime: "
        + ("slow cooling" if T_quench_C is None else "quench")
    )

    # Add RT_composition as constant/ramped composition on the heating branch.
    # RT_* values are deliberately extended up to T_aMelts_min_C. This keeps
    # the measured RT assemblage below the user-defined aMELTS reliability
    # limit, while aMELTS is used above that limit.
    phase_mass_df = add_low_T_RT_columns(
        phase_mass_df=phase_mass_df,
        RT_min_dict=RT_min_dict,
        T_cryst_C=T_cryst_C,
        dT_cryst_C=dT_cryst_C,
        T_aMelts_min_C=T_aMelts_min_C,
    )

    # Apply all cooling-branch phase-history limits before producing the
    # simplified dataframe. This is deliberately done before simplification so
    # both the detailed and simplified plots reflect the same final phase
    # history.
    phase_mass_df = apply_cooling_branch_phase_limits(
        phase_mass_df=phase_mass_df,
        T_aMelts_min_C=T_aMelts_min_C,
        T_quench_C=T_quench_C,
    )

    # Create simplified RT-style phase dataframe from the final limited phase
    # history. Do not simplify before applying cooling limits.
    phase_simple_df = simplify_phase_columns(phase_mass_df)

    if make_plot:
        RegTPP_plot_phase(
            phase_mass_df,
            legend_bottom=0.25,
            legend_y=0.015,
            figsize=(8, 5),
            legend_ncol=4,
            save_path=plot_path,
            show=show_plot,
        )
    
        RegTPP_plot_phase(
            phase_simple_df,
            legend_bottom=0.25,
            legend_y=0.015,
            figsize=(8, 5),
            legend_ncol=4,
            save_path=plot_path_simple,
            show=show_plot,
        )

    return phase_mass_df, phase_simple_df


def regTPP_viscosity(
    sample: str,
    buffer: str,
    phase_df: pd.DataFrame,
    visc_model: str = DEFAULT_LIQUID_VISC_MODEL,
    glass_wt_pct: float = 0.0,
    max_log_suspension_visc: float = 14.0,
    T_col: str = "T_C",
    direction_col: str = "direction",
    make_plot: bool = True,
    plot_path: str | Path | None = None,
    show_plot: bool = True,
) -> pd.DataFrame:
    """
    Calculate liquid and suspension viscosity on the full heating/cooling
    RegTPP temperature path.

    Liquid viscosity is calculated from aMELTS liquid composition.
    Suspension viscosity is then calculated from liquid viscosity and the
    dense-basis solid volume fraction.
    
    visc_model:
    Liquid-viscosity formulation to use. If omitted, the default defined by
    DEFAULT_LIQUID_VISC_MODEL in p01_config/model_settings.py is used.
    Available options are "sehlke", "hui", "shaw", and "average".
    """

    from p06_workflows.get_l_viscs import get_l_viscs

    df = phase_df.copy()

    if T_col not in df.columns:
        if df.index.name == T_col:
            df = df.reset_index()
        else:
            raise KeyError(f"phase_df must contain {T_col!r}.")

    if direction_col not in df.columns:
        df[direction_col] = "heating"

    df[T_col] = df[T_col].astype(float)

    phase_cols = get_phase_cols(df, include_RT=True)
    if len(phase_cols) == 0:
        raise ValueError("No phase columns were found in phase_df.")

    out_parts = []
    aMelts_ID = f"{sample}_{buffer}"

    for direction, dir_df in df.groupby(direction_col, sort=False):
        dir_df = dir_df.copy()
        dir_df = dir_df.groupby(T_col, as_index=False, sort=False).first()

        T_index = pd.Index(
            dir_df[T_col].astype(float),
            name=T_col,
        )

        phase_mass = dir_df[phase_cols].apply(
            pd.to_numeric,
            errors="coerce",
        ).fillna(0.0)

        # Liquid and glass are matrix phases, not suspended crystals.
        liquid_cols = [
            c for c in phase_cols
            if "liquid" in c.lower()
        ]

        glass_cols = [
            c for c in phase_cols
            if "glass" in c.lower()
        ]

        liquid_mass = (
            phase_mass[liquid_cols].sum(axis=1)
            if liquid_cols
            else pd.Series(0.0, index=phase_mass.index)
        )

        glass_mass = (
            phase_mass[glass_cols].sum(axis=1)
            if glass_cols
            else pd.Series(0.0, index=phase_mass.index)
        )

        total_mass = phase_mass.sum(axis=1)

        # Crystalline fraction excludes liquid, RT glass and quench glass.
        crystalline_mass = total_mass - liquid_mass - glass_mass

        phi_s_dense = pd.Series(
            np.where(
                total_mass > 0.0,
                crystalline_mass / total_mass,
                np.nan,
            ),
            index=T_index,
            name="phi_s_dense",
        ).clip(lower=0.0, upper=1.0)

        l_viscs = get_l_viscs(
            aMelts_ID=aMelts_ID,
            T_C=T_index.to_numpy(dtype=float),
            sample=sample,
            glass_wt_pct=glass_wt_pct,
        )

        l_visc_col = f"l_visc_{visc_model}"
        if l_visc_col not in l_viscs:
            raise KeyError(
                f"{l_visc_col!r} not found. Available viscosity models are: "
                + ", ".join(l_viscs.keys())
            )

        l_visc_logPas = l_viscs[l_visc_col].copy()
        l_visc_logPas.index = T_index
        l_visc_logPas.name = "l_visc_logPas"

        eta_sus_logPas = get_sus_visc(
            l_visc=l_visc_logPas,
            phi=phi_s_dense,
            max_log_visc=max_log_suspension_visc,
        )
        
        eta_sus_logPas = eta_sus_logPas.reindex(T_index)
        eta_sus_logPas.name = "eta_sus_logPas"

        dir_out = pd.DataFrame({
            T_col: T_index.to_numpy(dtype=float),
            direction_col: direction,
            "visc_model": visc_model,
            "l_visc_logPas": l_visc_logPas.to_numpy(dtype=float),
            "eta_sus_logPas": eta_sus_logPas.to_numpy(dtype=float),
            "phi_s_dense": phi_s_dense.to_numpy(dtype=float),
        })

        out_parts.append(dir_out)

    viscosity_df = pd.concat(out_parts, ignore_index=True)

    if make_plot:
        RegTPP_plot_property(
            viscosity_df,
            y_cols_left=[
                "l_visc_logPas",
                "eta_sus_logPas",
            ],
            y_cols_right=[
                "phi_s_dense",
            ],
            title=None,
            ylabel_left=r"log$_{10}$ viscosity (Pa s)",
            ylabel_right="Crystalline mass fraction",
            save_path=plot_path,
            show=show_plot,
            figsize=(8, 5),
            legend_bottom=0.25,
            legend_y=0.015,
            legend_ncol=3,
            plot_order=[
                "l_visc_logPas",
                "eta_sus_logPas",
                "phi_s_dense",
            ],
        )

    return viscosity_df


def regTPP_density_to_full_density(
    sample: str,
    phase_df: pd.DataFrame,
    l_visc_logPas: pd.Series,
    rho_bulk_RT_g_cm3: float,
    P: float | None = None,
    eta_full_logPas: float | None = None,
    liquid_onset_min: float | None = None,
    max_log_suspension_visc: float = 14.0,
    T_aMelts_min_C: float | None = None,
    T_quench_C: float | None = None,
    buffer: str | None = None,
    system_main_tbl_path: str | Path | None = None,
    T_col: str = "T_C",
    direction_col: str = "direction",
    make_plot: bool = True,
    plot_path: str | Path | None = None,
    show_plot: bool = True,
) -> pd.DataFrame:
    """
    This function is no longer used in the main workflow.  It has been replaced
    by regTPP_density_to_full_density_endmember_cooling(). This function used
    the simplified phases to predict properties for the cooling branch below 
    T_aMelts_min_C. The replacement function uses the last endmembers predicted
    by aMelts and extends these down to the minimum temperature.
    
    Predict heating-branch density from room temperature to full density.

    This is the first density-stage model for RegTPP. It uses the existing
    room-temperature mineral/glass density functions to calculate the dense
    solid density of the starting regolith, then combines this with a user
    supplied initial bulk density. Initial porosity/relative density is held
    constant until the first liquid appears. After onset, relative density is
    calculated with the same empirical liquid-onset to suspension-viscosity
    workflow used in p07_runs/260405_densific.

    Inputs
    ------
    sample:
        Regolith/simulant name in regolith_comp.xlsx.
    phase_df:
        Output from regTPP_phase(), normally phase_simple_df. Must contain T_C,
        direction, and phase mass/wt columns including a liquid column where
        liquid exists.
    l_visc_logPas:
        Liquid viscosity series in log10(Pa.s), indexed by temperature in degC.
    rho_bulk_RT_g_cm3:
        User supplied room-temperature bulk density of the granular regolith.
    P:
        Optional override for the empirical densification exponent. If None, the
        default defined by p05_models.densif_empirical is used.    
    eta_full_logPas:
        Optional override for the full-density suspension-viscosity threshold in
        log10(Pa.s). If None, the calibrated default defined by
        p05_models.densif_empirical is used.
    liquid_onset_min:
        Optional override for the liquid-fraction onset threshold. If None, the
        default defined by p05_models.densif_empirical is used.
    max_log_suspension_visc:
        Upper cap applied to suspension viscosity. This avoids losing the
        high-viscosity pre-collapse region to NaN values.
    T_aMelts_min_C:
        Retained for compatibility and diagnostic output. The phase-history
        handover should already have been applied in regTPP_phase().
        Density source selection is controlled by the phase_source column.
    T_quench_C:
        Retained for compatibility. Quench/freeze behaviour should already be
        encoded in phase_df through phase_source and is_quenched.
    make_plot:
        If True, make the density diagnostic plot inside this workflow
        function.
    plot_path:
        Optional path for saving the density plot. If None, the plot is not
        saved.
    show_plot:
        If True, display the plot with plt.show().

    Output
    ------
    pd.DataFrame indexed by T_C with columns:
        rho_bulk_g_cm3, rho_dense_solid_g_cm3, rho_rel, eta_sus_logPas,
        liquid_fraction, phi_s_dense, curve_x, curve_F, T_onset, T_full.
    """

    if rho_bulk_RT_g_cm3 <= 0:
        raise ValueError("rho_bulk_RT_g_cm3 must be > 0.")

    df = phase_df.copy()

    if T_col not in df.columns:
        if df.index.name == T_col:
            df = df.reset_index()
        else:
            raise KeyError(f"phase_df must contain a {T_col!r} column.")

    df[T_col] = df[T_col].astype(float)

    if direction_col in df.columns:
        heat_df = df.loc[
            df[direction_col].astype(str).str.lower() == "heating"
        ].copy()
    else:
        heat_df = df.copy()

    if heat_df.empty:
        raise ValueError("No heating rows were found in phase_df.")

    heat_df = heat_df.sort_values(T_col)
    heat_df = heat_df.groupby(T_col, as_index=False).first()
    T_index = pd.Index(heat_df[T_col].astype(float), name="T_C")

    phase_cols = get_phase_cols(heat_df, include_RT=True)
    if len(phase_cols) == 0:
        raise ValueError("No phase columns were found in phase_df.")

    phase_mass = heat_df[phase_cols].apply(pd.to_numeric, errors="coerce")
    phase_mass = phase_mass.fillna(0.0)

    liquid_cols = [c for c in phase_cols if "liquid" in c.lower()]
    liquid_mass = phase_mass[liquid_cols].sum(axis=1) if liquid_cols else 0.0
    total_mass = phase_mass.sum(axis=1)

    liquid_fraction = pd.Series(
        np.where(total_mass > 0, liquid_mass / total_mass, np.nan),
        index=T_index,
        name="liquid_fraction",
    ).clip(lower=0.0, upper=1.0)

    solid_mass = total_mass - liquid_mass
    solid_mass_max = solid_mass.max()
    if not np.isfinite(solid_mass_max) or solid_mass_max <= 0:
        raise ValueError("Could not calculate solid mass fraction from phase_df.")

    phi_s_dense = pd.Series(
        solid_mass / solid_mass_max,
        index=T_index,
        name="phi_s_dense",
    ).clip(lower=0.0, upper=1.0)

    l_visc_logPas = l_visc_logPas.copy()
    l_visc_logPas.index = l_visc_logPas.index.astype(float)
    l_visc_logPas = l_visc_logPas.sort_index()
    l_visc_logPas.name = "l_visc_logPas"

    # Interpolate liquid viscosity onto the heating temperature path. This
    # keeps the density output on the same grid as the RegTPP phase history.
    l_visc_on_path = (
        l_visc_logPas
        .reindex(l_visc_logPas.index.union(T_index))
        .sort_index()
        .interpolate(method="index")
        .reindex(T_index)
    )
    l_visc_on_path.name = "l_visc_logPas"

    eta_sus_logPas = get_sus_visc(
        l_visc=l_visc_logPas,
        phi=phi_s_dense,
        max_log_visc=max_log_suspension_visc,
    )
    
    eta_sus_logPas = eta_sus_logPas.reindex(T_index)
    eta_sus_logPas.name = "eta_sus_logPas"

    # Dense RT solid density from the existing mineral/glass density functions.
    # The mineral composition is converted to endmembers; glass density uses the
    # current whole-sample oxide composition as the glass-composition proxy.
    RT_major_wtpct = sample_m_comp_to_dict(sample, normalise=True)
    RT_endm_wtpct = major_m_dict_to_endm(RT_major_wtpct, drop_glass=True)
    glass_ox_wtpct = sample_ox_comp_to_dict(
        sample=sample,
        fe_mode="auto_fe",
        normalise=True,
    )
    glass_ox_molpct = wt_to_mol(glass_ox_wtpct)

    rho_m = mineral_density_from_wtpct(RT_endm_wtpct, T_index.to_numpy())
    rho_gl = fluegel_density(glass_ox_molpct, T_index.to_numpy())

    if isinstance(rho_m, pd.Series):
        rho_m = rho_m.reindex(T_index.to_numpy()).to_numpy(dtype=float)
    else:
        rho_m = np.asarray(rho_m, dtype=float)

    if isinstance(rho_gl, pd.Series):
        rho_gl = rho_gl.reindex(T_index.to_numpy()).to_numpy(dtype=float)
    else:
        rho_gl = np.asarray(rho_gl, dtype=float)

    # Heating dense density from the heating phase assemblage. Below
    # T_aMelts_min_C this should be the RT_* assemblage created by
    # add_low_T_RT_columns(); above it, aMELTS system mass/V is preferred.
    glass_cols_heat = [c for c in phase_cols if "glass" in c.lower()]
    liquid_cols_heat = [c for c in phase_cols if "liquid" in c.lower()]
    glass_mass_heat = (
        phase_mass[glass_cols_heat].sum(axis=1)
        if glass_cols_heat else pd.Series(0.0, index=heat_df.index)
    )
    liquid_mass_heat_for_density = (
        phase_mass[liquid_cols_heat].sum(axis=1)
        if liquid_cols_heat else pd.Series(0.0, index=heat_df.index)
    )

    # Treat any liquid as glass only for the fallback phase-assemblage density.
    # In the aMELTS range this fallback is overwritten by system mass/V.
    glass_wtfrac_heat = pd.Series(
        np.where(
            total_mass > 0,
            (glass_mass_heat + liquid_mass_heat_for_density) / total_mass,
            float(RT_major_wtpct.get("glass", 0.0)) / 100.0,
        ),
        index=T_index,
        name="glass_wtfrac_heating",
    ).clip(lower=0.0, upper=1.0)
    mineral_wtfrac_heat = 1.0 - glass_wtfrac_heat

    rho_dense_phase_model = 1.0 / (
        mineral_wtfrac_heat.to_numpy(dtype=float) / rho_m
        + glass_wtfrac_heat.to_numpy(dtype=float) / rho_gl
    )

    rho_dense_RT_model = pd.Series(
        rho_dense_phase_model,
        index=T_index,
        name="rho_dense_RT_model_g_cm3",
    )

    # Where aMELTS system output is available, use system mass / system volume
    # as the dense-system density. This is preferred in the liquid-bearing
    # interval because the composition has moved into the aMELTS assemblage,
    # rather than the original RT mineral + glass mixture.
    rho_aMelts_system = pd.Series(np.nan, index=T_index, name="rho_aMelts_system_g_cm3")

    if system_main_tbl_path is None and buffer is not None:
        system_main_tbl_path = (
            ROOT / "p02_data" / "raw" / "aMelts" /
            f"{sample}_{buffer}" / "output" / "System_main_tbl.txt"
        )

    if system_main_tbl_path is not None:
        rho_sys_raw = read_aMelts_system_density(system_main_tbl_path)
        sys_index = rho_sys_raw.index.astype(float)
        T_min_sys = float(sys_index.min())
        T_max_sys = float(sys_index.max())

        rho_sys_interp = (
            rho_sys_raw
            .reindex(rho_sys_raw.index.union(T_index))
            .sort_index()
            .interpolate(method="index")
            .reindex(T_index)
        )

        in_sys_range = (T_index >= T_min_sys) & (T_index <= T_max_sys)
        rho_aMelts_system.loc[in_sys_range] = rho_sys_interp.loc[in_sys_range]

    rho_dense_solid = rho_dense_RT_model.copy()
    rho_dense_solid.name = "rho_dense_solid_g_cm3"
    rho_dense_source = pd.Series("RT_model", index=T_index, name="rho_dense_source")

    # Use the phase history as the single source of truth. Rows labelled
    # aMELTS_equilibrium can use System_main_tbl density. Rows labelled
    # RT_mineralogy, aMELTS_min_hold, or quenched_from_aMELTS use the
    # phase-assemblage density model.
    if "phase_source" in heat_df.columns:
        phase_source_heat = pd.Series(
            heat_df["phase_source"].astype(str).to_numpy(),
            index=T_index,
        )
    else:
        # Backward-compatible fallback for old phase tables without
        # phase_source. This should not be used by the current workflow.
        if T_aMelts_min_C is None:
            phase_source_heat = pd.Series("aMELTS_equilibrium", index=T_index)
        else:
            phase_source_heat = pd.Series(
                np.where(
                    T_index >= float(T_aMelts_min_C),
                    "aMELTS_equilibrium",
                    "RT_mineralogy",
                ),
                index=T_index,
            )

    use_sys = (
        rho_aMelts_system.notna()
        & (phase_source_heat == "aMELTS_equilibrium")
    )

    rho_dense_solid.loc[use_sys] = rho_aMelts_system.loc[use_sys]
    rho_dense_source.loc[use_sys] = "aMelts_system_mass_over_V"

    rho_rel0 = float(rho_bulk_RT_g_cm3) / float(rho_dense_solid.iloc[0])

    densif_kwargs = {
        "eta_sus_logPas": eta_sus_logPas,
        "liquid_fraction": liquid_fraction,
        "rho_rel0": rho_rel0,
    }
    
    if P is not None:
        densif_kwargs["P"] = P
    
    if eta_full_logPas is not None:
        densif_kwargs["eta_full_logPas"] = eta_full_logPas
    
    if liquid_onset_min is not None:
        densif_kwargs["liquid_onset_min"] = liquid_onset_min
    
    densif_df = empirical_densification_outputs(**densif_kwargs)
    
    P_used = float(densif_df["P"].iloc[0])
    eta_full_logPas_used = float(
        densif_df["eta_full_logPas"].iloc[0]
    )
    liquid_onset_min_used = float(
        densif_df["liquid_onset_min"].iloc[0]
    )
    
    T_liquid_onset = float(densif_df["T_onset"].iloc[0])

    out = pd.DataFrame(index=T_index)
    out["rho_dense_solid_g_cm3"] = rho_dense_solid
    out["rho_rel"] = densif_df["rho_rel"]

    # Before liquid appears, porosity should remain constant if there is no
    # particle rearrangement. Therefore relative density, not bulk density, is
    # held constant. Bulk density follows the dense-solid thermal expansion.
    T_onset = densif_df["T_onset"].iloc[0]
    if np.isfinite(T_onset):
        pre_onset = out.index < T_onset
        out.loc[pre_onset, "rho_rel"] = rho_rel0

    out["rho_bulk_g_cm3"] = out["rho_rel"] * out["rho_dense_solid_g_cm3"]

    out["rho_dense_RT_model_g_cm3"] = rho_dense_RT_model
    out["rho_aMelts_system_g_cm3"] = rho_aMelts_system
    out["rho_dense_source"] = rho_dense_source
    out["l_visc_logPas"] = l_visc_on_path
    out["eta_sus_logPas"] = eta_sus_logPas
    out["phi_s_dense"] = phi_s_dense
    out["liquid_fraction"] = liquid_fraction
    out["curve_x"] = densif_df["curve_x"]
    out["curve_F"] = densif_df["curve_F"]
    out["T_liquid_onset"] = T_liquid_onset
    out["T_onset"] = densif_df["T_onset"]
    out["T_full"] = densif_df["T_full"]
    out["rho_bulk_RT_g_cm3"] = rho_bulk_RT_g_cm3
    out["rho_rel0_RT"] = rho_rel0
    out["P"] = P_used
    out["eta_full_logPas"] = eta_full_logPas_used
    out["liquid_onset_min"] = liquid_onset_min_used
    out["T_C"] = out.index.astype(float)
    out["direction"] = "heating"

    # Add a cooling branch for plotting/diagnostics. The heating calculation
    # above is left unchanged. On cooling, the current first-pass assumption is
    # that the relative density reached at the end of heating is retained.
    # Dense-system density is taken from aMELTS mass/V where available, with the
    # RT mineral/glass model used only as a fallback where no aMELTS system
    # density is available.
    if direction_col in df.columns:
        cool_df = df.loc[
            df[direction_col].astype(str).str.lower() == "cooling"
        ].copy()
    else:
        cool_df = pd.DataFrame()

    if not cool_df.empty:
        cool_df = cool_df.groupby(T_col, as_index=False, sort=False).first()
        cool_df = cool_df.sort_values(T_col, ascending=False)
        T_cool_index = pd.Index(cool_df[T_col].astype(float), name="T_C")

        rho_m_cool = mineral_density_from_wtpct(
            RT_endm_wtpct,
            T_cool_index.to_numpy(),
        )
        rho_gl_cool = fluegel_density(
            glass_ox_molpct,
            T_cool_index.to_numpy(),
        )

        rho_m_cool = np.asarray(rho_m_cool, dtype=float)
        rho_gl_cool = np.asarray(rho_gl_cool, dtype=float)

        # Cooling dense density must follow the *cooling phase assemblage*,
        # not the original RT glass fraction. This is important after a
        # quench, where liquid has been converted to quench_glass in
        # phase_df. The current approximation still uses the RT mineral
        # density model for all non-glass solids and the whole-sample oxide
        # composition as the glass-composition proxy, but the glass/mineral
        # weighting now comes from the cooling branch phase columns.
        cool_phase_cols = get_phase_cols(cool_df, include_RT=True)
        cool_phase_mass = cool_df[cool_phase_cols].apply(
            pd.to_numeric, errors="coerce"
        ).fillna(0.0)

        glass_cols_cool = [
            c for c in cool_phase_cols
            if "glass" in c.lower()
        ]
        liquid_cols_cool = [
            c for c in cool_phase_cols
            if "liquid" in c.lower()
        ]

        glass_mass_cool = (
            cool_phase_mass[glass_cols_cool].sum(axis=1)
            if glass_cols_cool else 0.0
        )
        liquid_mass_cool = (
            cool_phase_mass[liquid_cols_cool].sum(axis=1)
            if liquid_cols_cool else 0.0
        )
        total_mass_cool = cool_phase_mass.sum(axis=1)

        # Treat any remaining liquid as glass for this dense-solid cooling
        # approximation. In the fast-cooling/quench branch, liquid should
        # already have been moved into quench_glass, so this is mainly a
        # fallback for edge cases.
        glass_wtfrac_cool = pd.Series(
            np.where(
                total_mass_cool > 0,
                (glass_mass_cool + liquid_mass_cool) / total_mass_cool,
                float(glass_wtfrac_heat.iloc[-1]),
            ),
            index=T_cool_index,
            name="glass_wtfrac_cooling",
        ).clip(lower=0.0, upper=1.0)

        mineral_wtfrac_cool = 1.0 - glass_wtfrac_cool

        rho_dense_RT_cool = 1.0 / (
            mineral_wtfrac_cool.to_numpy(dtype=float) / rho_m_cool
            + glass_wtfrac_cool.to_numpy(dtype=float) / rho_gl_cool
        )

        rho_dense_RT_cool = pd.Series(
            rho_dense_RT_cool,
            index=T_cool_index,
            name="rho_dense_RT_model_g_cm3",
        )

        rho_aMelts_cool = pd.Series(
            np.nan,
            index=T_cool_index,
            name="rho_aMelts_system_g_cm3",
        )

        if system_main_tbl_path is not None:
            rho_sys_raw = read_aMelts_system_density(system_main_tbl_path)
            sys_index = rho_sys_raw.index.astype(float)
            T_min_sys = float(sys_index.min())
            T_max_sys = float(sys_index.max())

            rho_sys_interp = (
                rho_sys_raw
                .reindex(rho_sys_raw.index.union(T_cool_index))
                .sort_index()
                .interpolate(method="index")
                .reindex(T_cool_index)
            )

            in_sys_range = (
                (T_cool_index >= T_min_sys)
                & (T_cool_index <= T_max_sys)
            )
            rho_aMelts_cool.loc[in_sys_range] = rho_sys_interp.loc[in_sys_range]

        rho_dense_cool = rho_dense_RT_cool.copy()
        rho_dense_cool.name = "rho_dense_solid_g_cm3"
        rho_dense_source_cool = pd.Series(
            "RT_model_cooling_fallback",
            index=T_cool_index,
            name="rho_dense_source",
        )

        # Use the phase history as the single source of truth. This means:
        #   aMELTS_equilibrium     -> System_main_tbl density
        #   aMELTS_min_hold        -> phase-assemblage density
        #   quenched_from_aMELTS   -> phase-assemblage density
        #   RT_mineralogy          -> phase-assemblage density
        if "phase_source" in cool_df.columns:
            phase_source_cool = pd.Series(
                cool_df["phase_source"].astype(str).to_numpy(),
                index=T_cool_index,
            )
        else:
            # Backward-compatible fallback for old phase tables without
            # phase_source. This should not be used by the current workflow.
            if T_aMelts_min_C is None:
                phase_source_cool = pd.Series("aMELTS_equilibrium", index=T_cool_index)
            else:
                phase_source_cool = pd.Series(
                    np.where(
                        T_cool_index >= float(T_aMelts_min_C),
                        "aMELTS_equilibrium",
                        "aMELTS_min_hold",
                    ),
                    index=T_cool_index,
                )

        use_sys_cool = (
            rho_aMelts_cool.notna()
            & (phase_source_cool == "aMELTS_equilibrium")
        )
        
        rho_dense_cool.loc[use_sys_cool] = rho_aMelts_cool.loc[use_sys_cool]
        rho_dense_source_cool.loc[use_sys_cool] = "aMelts_system_mass_over_V"
        rho_dense_source_cool.loc[~use_sys_cool] = "phase_assemblage_glass_model"

        rho_rel_cool_value = float(out["rho_rel"].iloc[-1])

        cool_out = pd.DataFrame(index=T_cool_index)
        cool_out["rho_dense_solid_g_cm3"] = rho_dense_cool
        cool_out["rho_rel"] = rho_rel_cool_value
        cool_out["rho_bulk_g_cm3"] = (
            cool_out["rho_rel"]
            * cool_out["rho_dense_solid_g_cm3"]
        )
        cool_out["rho_dense_RT_model_g_cm3"] = rho_dense_RT_cool
        cool_out["rho_aMelts_system_g_cm3"] = rho_aMelts_cool
        cool_out["rho_dense_source"] = rho_dense_source_cool
        cool_out["l_visc_logPas"] = np.nan
        cool_out["eta_sus_logPas"] = np.nan
        cool_out["phi_s_dense"] = np.nan
        cool_out["liquid_fraction"] = np.nan
        cool_out["curve_x"] = np.nan
        cool_out["curve_F"] = np.nan
        cool_out["T_liquid_onset"] = T_liquid_onset
        cool_out["T_onset"] = densif_df["T_onset"].iloc[0]
        cool_out["T_full"] = densif_df["T_full"].iloc[0]
        cool_out["rho_bulk_RT_g_cm3"] = rho_bulk_RT_g_cm3
        cool_out["rho_rel0_RT"] = rho_rel0
        cool_out["P"] = P_used
        cool_out["eta_full_logPas"] = eta_full_logPas_used
        cool_out["liquid_onset_min"] = liquid_onset_min_used
        cool_out["T_C"] = cool_out.index.astype(float)
        cool_out["direction"] = "cooling"

        out = pd.concat([out, cool_out], axis=0, sort=False)

    # Remove duplicated T_C index to avoid ambiguity with the T_C column.
    out = out.reset_index(drop=True)

    if make_plot:
        RegTPP_plot_property(
            out,
            y_cols_left=[
                "rho_bulk_g_cm3",
                "rho_dense_solid_g_cm3",
            ],
            y_cols_right=[
                "rho_rel",
            ],
            title= None,
            ylabel_left="Density (g/cm³)",
            ylabel_right="Relative density",
            figsize=(8, 5),
            legend_bottom=0.25,
            legend_y=0.015,
            legend_ncol=3,
            plot_order=[
                "rho_dense_solid_g_cm3",
                "rho_rel",
                "rho_bulk_g_cm3",]
        )

    return out


def regTPP_density_to_full_density_endmember_cooling(
    sample: str,
    phase_df: pd.DataFrame,
    endmember_phase_df: pd.DataFrame,
    viscosity_df: pd.DataFrame,
    rho_bulk_RT_g_cm3: float,
    P: float | None = None,
    eta_full_logPas: float | None = None,
    liquid_onset_min: float | None = None,
    max_log_suspension_visc: float = 14.0,
    T_aMelts_min_C: float | None = None,
    T_quench_C: float | None = None,
    buffer: str | None = None,
    system_main_tbl_path: str | Path | None = None,
    T_col: str = "T_C",
    direction_col: str = "direction",
    make_plot: bool = True,
    plot_path: str | Path | None = None,
    show_plot: bool = True,
) -> pd.DataFrame:
    """
    Duplicate of regTPP_density_to_full_density(), except that the cooling
    fallback density uses the full bulk endmember dataframe rather than the
    simplified RT mineral-to-endmember approximation.

    Valid aMELTS equilibrium rows still use System_main_tbl mass / volume.
    Only non-aMELTS cooling rows, such as aMELTS_min_hold or quenched rows,
    use the endmember-based cooling fallback.
    """

    if endmember_phase_df is None:
        raise ValueError(
            "endmember_phase_df must be supplied. "
            "Use regTPP_density_to_full_density() for the original density method."
        )

    if rho_bulk_RT_g_cm3 <= 0:
        raise ValueError("rho_bulk_RT_g_cm3 must be > 0.")

    df = phase_df.copy()

    if T_col not in df.columns:
        if df.index.name == T_col:
            df = df.reset_index()
        else:
            raise KeyError(f"phase_df must contain a {T_col!r} column.")

    df[T_col] = df[T_col].astype(float)

    if direction_col in df.columns:
        heat_df = df.loc[
            df[direction_col].astype(str).str.lower() == "heating"
        ].copy()
    else:
        heat_df = df.copy()

    if heat_df.empty:
        raise ValueError("No heating rows were found in phase_df.")

    heat_df = heat_df.sort_values(T_col)
    heat_df = heat_df.groupby(T_col, as_index=False).first()
    T_index = pd.Index(heat_df[T_col].astype(float), name="T_C")

    phase_cols = get_phase_cols(heat_df, include_RT=True)
    if len(phase_cols) == 0:
        raise ValueError("No phase columns were found in phase_df.")

    phase_mass = heat_df[phase_cols].apply(pd.to_numeric, errors="coerce")
    phase_mass = phase_mass.fillna(0.0)

    liquid_cols = [c for c in phase_cols if "liquid" in c.lower()]
    liquid_mass = phase_mass[liquid_cols].sum(axis=1) if liquid_cols else 0.0
    total_mass = phase_mass.sum(axis=1)

    liquid_fraction = pd.Series(
        np.where(total_mass > 0, liquid_mass / total_mass, np.nan),
        index=T_index,
        name="liquid_fraction",
    ).clip(lower=0.0, upper=1.0)

    solid_mass = total_mass - liquid_mass
    solid_mass_max = solid_mass.max()
    if not np.isfinite(solid_mass_max) or solid_mass_max <= 0:
        raise ValueError("Could not calculate solid mass fraction from phase_df.")

    phi_s_dense = pd.Series(
        solid_mass / solid_mass_max,
        index=T_index,
        name="phi_s_dense",
    ).clip(lower=0.0, upper=1.0)

    # Viscosity is calculated upstream by regTPP_viscosity().
    # The density workflow only aligns those values to the heating grid.
    visc_heat = viscosity_df.loc[
        viscosity_df[direction_col].astype(str).str.lower() == "heating"
    ].copy()

    if visc_heat.empty:
        raise ValueError("No heating rows were found in viscosity_df.")

    visc_heat[T_col] = visc_heat[T_col].astype(float)
    visc_heat = visc_heat.groupby(T_col, as_index=False).first()
    visc_heat = visc_heat.set_index(T_col).reindex(T_index)

    l_visc_on_path = visc_heat["l_visc_logPas"]
    eta_sus_logPas = visc_heat["eta_sus_logPas"]
    phi_s_dense = visc_heat["phi_s_dense"]

    l_visc_on_path.name = "l_visc_logPas"
    eta_sus_logPas.name = "eta_sus_logPas"
    phi_s_dense.name = "phi_s_dense"

    RT_major_wtpct = sample_m_comp_to_dict(sample, normalise=True)
    RT_endm_wtpct = major_m_dict_to_endm(RT_major_wtpct, drop_glass=True)

    glass_ox_wtpct = sample_ox_comp_to_dict(
        sample=sample,
        fe_mode="auto_fe",
        normalise=True,
    )
    glass_ox_molpct = wt_to_mol(glass_ox_wtpct)

    rho_m = mineral_density_from_wtpct(RT_endm_wtpct, T_index.to_numpy())
    rho_gl = fluegel_density(glass_ox_molpct, T_index.to_numpy())

    rho_m = np.asarray(rho_m, dtype=float)
    rho_gl = np.asarray(rho_gl, dtype=float)

    glass_cols_heat = [c for c in phase_cols if "glass" in c.lower()]
    liquid_cols_heat = [c for c in phase_cols if "liquid" in c.lower()]

    glass_mass_heat = (
        phase_mass[glass_cols_heat].sum(axis=1)
        if glass_cols_heat else pd.Series(0.0, index=heat_df.index)
    )
    liquid_mass_heat_for_density = (
        phase_mass[liquid_cols_heat].sum(axis=1)
        if liquid_cols_heat else pd.Series(0.0, index=heat_df.index)
    )

    glass_wtfrac_heat = pd.Series(
        np.where(
            total_mass > 0,
            (glass_mass_heat + liquid_mass_heat_for_density) / total_mass,
            float(RT_major_wtpct.get("glass", 0.0)) / 100.0,
        ),
        index=T_index,
        name="glass_wtfrac_heating",
    ).clip(lower=0.0, upper=1.0)

    mineral_wtfrac_heat = 1.0 - glass_wtfrac_heat

    rho_dense_phase_model = 1.0 / (
        mineral_wtfrac_heat.to_numpy(dtype=float) / rho_m
        + glass_wtfrac_heat.to_numpy(dtype=float) / rho_gl
    )

    rho_dense_RT_model = pd.Series(
        rho_dense_phase_model,
        index=T_index,
        name="rho_dense_RT_model_g_cm3",
    )

    rho_aMelts_system = pd.Series(
        np.nan,
        index=T_index,
        name="rho_aMelts_system_g_cm3",
    )

    if system_main_tbl_path is None and buffer is not None:
        system_main_tbl_path = (
            ROOT / "p02_data" / "raw" / "aMelts" /
            f"{sample}_{buffer}" / "output" / "System_main_tbl.txt"
        )

    if system_main_tbl_path is not None:
        rho_sys_raw = read_aMelts_system_density(system_main_tbl_path)
        sys_index = rho_sys_raw.index.astype(float)
        T_min_sys = float(sys_index.min())
        T_max_sys = float(sys_index.max())

        rho_sys_interp = (
            rho_sys_raw
            .reindex(rho_sys_raw.index.union(T_index))
            .sort_index()
            .interpolate(method="index")
            .reindex(T_index)
        )

        in_sys_range = (T_index >= T_min_sys) & (T_index <= T_max_sys)
        rho_aMelts_system.loc[in_sys_range] = rho_sys_interp.loc[in_sys_range]

    rho_dense_solid = rho_dense_RT_model.copy()
    rho_dense_solid.name = "rho_dense_solid_g_cm3"
    rho_dense_source = pd.Series("RT_model", index=T_index, name="rho_dense_source")

    if "phase_source" in heat_df.columns:
        phase_source_heat = pd.Series(
            heat_df["phase_source"].astype(str).to_numpy(),
            index=T_index,
        )
    else:
        if T_aMelts_min_C is None:
            phase_source_heat = pd.Series("aMELTS_equilibrium", index=T_index)
        else:
            phase_source_heat = pd.Series(
                np.where(
                    T_index >= float(T_aMelts_min_C),
                    "aMELTS_equilibrium",
                    "RT_mineralogy",
                ),
                index=T_index,
            )

    use_sys = (
        rho_aMelts_system.notna()
        & (phase_source_heat == "aMELTS_equilibrium")
    )

    rho_dense_solid.loc[use_sys] = rho_aMelts_system.loc[use_sys]
    rho_dense_source.loc[use_sys] = "aMelts_system_mass_over_V"

    rho_rel0 = float(rho_bulk_RT_g_cm3) / float(rho_dense_solid.iloc[0])

    densif_kwargs = {
        "eta_sus_logPas": eta_sus_logPas,
        "liquid_fraction": liquid_fraction,
        "rho_rel0": rho_rel0,
    }
    
    if P is not None:
        densif_kwargs["P"] = P
    
    if eta_full_logPas is not None:
        densif_kwargs["eta_full_logPas"] = eta_full_logPas
    
    if liquid_onset_min is not None:
        densif_kwargs["liquid_onset_min"] = liquid_onset_min
    
    densif_df = empirical_densification_outputs(**densif_kwargs)
    
    P_used = float(densif_df["P"].iloc[0])
    eta_full_logPas_used = float(
        densif_df["eta_full_logPas"].iloc[0]
    )
    liquid_onset_min_used = float(
        densif_df["liquid_onset_min"].iloc[0]
    )
    
    T_liquid_onset = float(densif_df["T_onset"].iloc[0])

    out = pd.DataFrame(index=T_index)
    out["rho_dense_solid_g_cm3"] = rho_dense_solid
    out["rho_rel"] = densif_df["rho_rel"]

    T_onset = densif_df["T_onset"].iloc[0]
    if np.isfinite(T_onset):
        pre_onset = out.index < T_onset
        out.loc[pre_onset, "rho_rel"] = rho_rel0

    out["rho_bulk_g_cm3"] = out["rho_rel"] * out["rho_dense_solid_g_cm3"]

    out["rho_dense_RT_model_g_cm3"] = rho_dense_RT_model
    out["rho_aMelts_system_g_cm3"] = rho_aMelts_system
    out["rho_dense_source"] = rho_dense_source
    out["l_visc_logPas"] = l_visc_on_path
    out["eta_sus_logPas"] = eta_sus_logPas
    out["phi_s_dense"] = phi_s_dense
    out["liquid_fraction"] = liquid_fraction
    out["curve_x"] = densif_df["curve_x"]
    out["curve_F"] = densif_df["curve_F"]
    out["T_liquid_onset"] = T_liquid_onset
    out["T_onset"] = densif_df["T_onset"]
    out["T_full"] = densif_df["T_full"]
    out["rho_bulk_RT_g_cm3"] = rho_bulk_RT_g_cm3
    out["rho_rel0_RT"] = rho_rel0
    out["P"] = P_used
    out["eta_full_logPas"] = eta_full_logPas_used
    out["liquid_onset_min"] = liquid_onset_min_used
    out["T_C"] = out.index.astype(float)
    out["direction"] = "heating"

    # Cooling branch
    # --------------

    if direction_col in df.columns:
        cool_df = df.loc[
            df[direction_col].astype(str).str.lower() == "cooling"
        ].copy()
    else:
        cool_df = pd.DataFrame()

    if not cool_df.empty:
        cool_df = cool_df.groupby(T_col, as_index=False, sort=False).first()
        cool_df = cool_df.sort_values(T_col, ascending=False)
        T_cool_index = pd.Index(cool_df[T_col].astype(float), name="T_C")

        # Align upstream viscosity output to the cooling temperature grid.
        visc_cool = viscosity_df.loc[
            viscosity_df[direction_col].astype(str).str.lower() == "cooling"
        ].copy()

        if visc_cool.empty:
            raise ValueError("No cooling rows were found in viscosity_df.")

        visc_cool[T_col] = visc_cool[T_col].astype(float)
        visc_cool = visc_cool.groupby(T_col, as_index=False).first()
        visc_cool = visc_cool.set_index(T_col).reindex(T_cool_index)

        rho_gl_cool = fluegel_density(
            glass_ox_molpct,
            T_cool_index.to_numpy(),
        )
        rho_gl_cool = np.asarray(rho_gl_cool, dtype=float)

        endm_df = endmember_phase_df.copy()

        if T_col not in endm_df.columns:
            if endm_df.index.name == T_col:
                endm_df = endm_df.reset_index()
            else:
                raise KeyError(
                    f"endmember_phase_df must contain {T_col!r}."
                )

        if direction_col in endm_df.columns:
            endm_cool_df = endm_df.loc[
                endm_df[direction_col].astype(str).str.lower() == "cooling"
            ].copy()
        else:
            endm_cool_df = endm_df.copy()

        endm_cool_df[T_col] = endm_cool_df[T_col].astype(float)

        endm_cool_df = (
            endm_cool_df
            .groupby(T_col, as_index=False, sort=False)
            .first()
        )

        endm_cool_df = endm_cool_df.set_index(T_col)

        endm_cool_df = (
            endm_cool_df
            .reindex(T_cool_index)
            .reset_index()
            .rename(columns={"index": T_col})
        )

        skip_cols = {
            T_col,
            direction_col,
            "phase_source",
            "cooling_regime",
            "is_quenched",
            "liquid",
            "glass",
        }

        rho_m_cool = mineral_density_from_endmember_molpct_series(
            endmember_df=endm_cool_df,
            T_C=endm_cool_df[T_col],
            skip_cols=skip_cols,
            print_missing=True,
        ).to_numpy(dtype=float)

        cool_phase_cols = get_phase_cols(cool_df, include_RT=True)
        cool_phase_mass = cool_df[cool_phase_cols].apply(
            pd.to_numeric, errors="coerce"
        ).fillna(0.0)

        glass_cols_cool = [
            c for c in cool_phase_cols
            if "glass" in c.lower()
        ]
        liquid_cols_cool = [
            c for c in cool_phase_cols
            if "liquid" in c.lower()
        ]

        glass_mass_cool = (
            cool_phase_mass[glass_cols_cool].sum(axis=1)
            if glass_cols_cool else 0.0
        )
        liquid_mass_cool = (
            cool_phase_mass[liquid_cols_cool].sum(axis=1)
            if liquid_cols_cool else 0.0
        )
        total_mass_cool = cool_phase_mass.sum(axis=1)

        glass_wtfrac_cool = pd.Series(
            np.where(
                total_mass_cool > 0,
                (glass_mass_cool + liquid_mass_cool) / total_mass_cool,
                float(glass_wtfrac_heat.iloc[-1]),
            ),
            index=T_cool_index,
            name="glass_wtfrac_cooling",
        ).clip(lower=0.0, upper=1.0)

        mineral_wtfrac_cool = 1.0 - glass_wtfrac_cool

        rho_dense_RT_cool = 1.0 / (
            mineral_wtfrac_cool.to_numpy(dtype=float) / rho_m_cool
            + glass_wtfrac_cool.to_numpy(dtype=float) / rho_gl_cool
        )

        rho_dense_RT_cool = pd.Series(
            rho_dense_RT_cool,
            index=T_cool_index,
            name="rho_dense_RT_model_g_cm3",
        )

        rho_aMelts_cool = pd.Series(
            np.nan,
            index=T_cool_index,
            name="rho_aMelts_system_g_cm3",
        )

        if system_main_tbl_path is not None:
            rho_sys_raw = read_aMelts_system_density(system_main_tbl_path)
            sys_index = rho_sys_raw.index.astype(float)
            T_min_sys = float(sys_index.min())
            T_max_sys = float(sys_index.max())

            rho_sys_interp = (
                rho_sys_raw
                .reindex(rho_sys_raw.index.union(T_cool_index))
                .sort_index()
                .interpolate(method="index")
                .reindex(T_cool_index)
            )

            in_sys_range = (
                (T_cool_index >= T_min_sys)
                & (T_cool_index <= T_max_sys)
            )
            rho_aMelts_cool.loc[in_sys_range] = rho_sys_interp.loc[in_sys_range]

        rho_dense_cool = rho_dense_RT_cool.copy()
        rho_dense_cool.name = "rho_dense_solid_g_cm3"

        rho_dense_source_cool = pd.Series(
            "endmember_cooling_fallback",
            index=T_cool_index,
            name="rho_dense_source",
        )

        if "phase_source" in cool_df.columns:
            phase_source_cool = pd.Series(
                cool_df["phase_source"].astype(str).to_numpy(),
                index=T_cool_index,
            )
        else:
            if T_aMelts_min_C is None:
                phase_source_cool = pd.Series(
                    "aMELTS_equilibrium",
                    index=T_cool_index,
                )
            else:
                phase_source_cool = pd.Series(
                    np.where(
                        T_cool_index >= float(T_aMelts_min_C),
                        "aMELTS_equilibrium",
                        "aMELTS_min_hold",
                    ),
                    index=T_cool_index,
                )

        use_sys_cool = (
            rho_aMelts_cool.notna()
            & (phase_source_cool == "aMELTS_equilibrium")
        )

        rho_dense_cool.loc[use_sys_cool] = rho_aMelts_cool.loc[use_sys_cool]
        rho_dense_source_cool.loc[use_sys_cool] = "aMelts_system_mass_over_V"

        rho_rel_cool_value = float(out["rho_rel"].iloc[-1])
        
        cool_out = pd.DataFrame(index=T_cool_index)
        cool_out["rho_dense_solid_g_cm3"] = rho_dense_cool
        cool_out["rho_rel"] = rho_rel_cool_value
        cool_out["rho_bulk_g_cm3"] = (
            cool_out["rho_rel"]
            * cool_out["rho_dense_solid_g_cm3"]
        )
        cool_out["rho_dense_RT_model_g_cm3"] = rho_dense_RT_cool
        cool_out["rho_aMelts_system_g_cm3"] = rho_aMelts_cool
        cool_out["rho_dense_source"] = rho_dense_source_cool
        cool_out["l_visc_logPas"] = visc_cool["l_visc_logPas"]
        cool_out["eta_sus_logPas"] = visc_cool["eta_sus_logPas"]
        cool_out["phi_s_dense"] = visc_cool["phi_s_dense"]
        cool_out["liquid_fraction"] = np.nan
        cool_out["curve_x"] = np.nan
        cool_out["curve_F"] = np.nan
        cool_out["T_liquid_onset"] = T_liquid_onset
        cool_out["T_onset"] = densif_df["T_onset"].iloc[0]
        cool_out["T_full"] = densif_df["T_full"].iloc[0]
        cool_out["rho_bulk_RT_g_cm3"] = rho_bulk_RT_g_cm3
        cool_out["rho_rel0_RT"] = rho_rel0
        cool_out["P"] = P_used
        cool_out["eta_full_logPas"] = eta_full_logPas_used
        cool_out["liquid_onset_min"] = liquid_onset_min_used
        cool_out["T_C"] = cool_out.index.astype(float)
        cool_out["direction"] = "cooling"

        out = pd.concat([out, cool_out], axis=0, sort=False)

    out = out.reset_index(drop=True)

    if make_plot:
        RegTPP_plot_property(
        out,
        y_cols_left=[
            "rho_bulk_g_cm3",
            "rho_dense_solid_g_cm3",
        ],
        y_cols_right=[
            "rho_rel",
        ],
        title=None,
        ylabel_left="Density (g/cm³)",
        ylabel_right="Relative density",
        save_path=plot_path,
        show=show_plot,
        figsize=(8, 5),
        legend_bottom=0.25,
        legend_y=0.015,
        legend_ncol=3,
        plot_order=[
            "rho_dense_solid_g_cm3",
            "rho_rel",
            "rho_bulk_g_cm3",
        ],
    )

    return out


def regTPP_bulk_endmember_phase(
    sample: str,
    buffer: str,
    phase_mass_df: pd.DataFrame,
    phase_simple_df: pd.DataFrame,
    T_aMelts_min_C: float | None,
    T_quench_C: float | None,
    T_col: str = "T_C",
    direction_col: str = "direction",
    make_plot: bool = True,
    plot_path: Path | str | None = None,
    show_plot: bool = True,
):
    """
    Build a RegTPP-style bulk endmember dataframe.

    Left-axis columns are solid endmembers.
    Right-axis columns are phase-style liquid/glass columns.

    Rules:
        - RT_mineralogy rows use the existing RT major-mineral to endmember map.
        - aMELTS equilibrium rows use the full aMELTS phase/endmember output.
        - aMELTS_min_hold rows hold the endmember assemblage at the same
          temperature used by the existing cooling hold rule.
        - quenched_from_aMELTS rows freeze the solid endmember assemblage at
          T_quench_C, while liquid is transferred to glass through the existing
          phase history.
    """

    # --- read and collapse raw aMELTS endmembers ---
    phase_endmember_df = read_aMelts_phase_endmember_df(
        sample=sample,
        buffer=buffer,
        print_missing_gfw=True,
    )

    bulk_endmember_df = get_bulk_endmember_df(
        phase_endmember_df,
    )

    diagnostic_cols = {
        "bulk_solid_mass_g",
        "bulk_solid_phase_moles",
        "bulk_endmember_moles_sum",
        "n_phases_used",
    }

    aMelts_endmember_cols = [
        c for c in bulk_endmember_df.columns
        if c != T_col and c not in diagnostic_cols
    ]

    # --- work on the RegTPP phase path, because it already contains the
    #     correct RT/aMELTS/hold/quench state information ---
    out = phase_mass_df[[T_col, direction_col, "phase_source"]].copy()

    if "cooling_regime" in phase_mass_df.columns:
        out["cooling_regime"] = phase_mass_df["cooling_regime"]

    if "is_quenched" in phase_mass_df.columns:
        out["is_quenched"] = phase_mass_df["is_quenched"]

    # Add liquid from the simplified phase dataframe.
    if "liquid" in phase_simple_df.columns:
        out["liquid"] = phase_simple_df["liquid"]
    else:
        out["liquid"] = 0.0
    
    # Keep all glass-like material as one right-axis series.
    # simplify_phase_columns already buckets RT_glass and quench_glass into
    # "glass" via PHASE_BUCKETS. The fallback below protects this function if
    # it is ever called with a less-simplified dataframe.
    if "glass" in phase_simple_df.columns:
        out["glass"] = phase_simple_df["glass"]
    else:
        glass_like_cols = [
            c for c in phase_mass_df.columns
            if str(c).lower() in {
                "glass",
                "rt_glass",
                "quench_glass",
                "quenched_glass",
            }
        ]
    
        if glass_like_cols:
            out["glass"] = phase_mass_df[glass_like_cols].sum(axis=1)
        else:
            out["glass"] = 0.0

    # --- RT endmember columns from existing major mineral mapping ---
    rt_phase_cols = [
        c for c in phase_mass_df.columns
        if c.startswith("RT_")
    ]

    rt_major_names = [
        c.replace("RT_", "", 1)
        for c in rt_phase_cols
    ]

    rt_endmember_names = []

    for major_name in rt_major_names:
        if major_name == "glass":
            continue

        mapped = major_m_dict_to_endm(
            {major_name: 1.0},
            drop_glass=False,
        )
        
        mapped.pop("glass", None)

        for endmember_name in mapped.keys():
            rt_endmember_names.append(_normalise_name(endmember_name))

    endmember_cols = sorted(set(aMelts_endmember_cols + rt_endmember_names))

    for col in endmember_cols:
        out[col] = np.nan

    # --- helper: interpolate aMELTS bulk endmembers at one temperature ---
    bulk_T = pd.to_numeric(bulk_endmember_df[T_col], errors="coerce").to_numpy()

    def _interp_bulk_endmembers_at_T(T_eval_C: float) -> dict[str, float]:
        vals = {}

        for col in aMelts_endmember_cols:
            y = pd.to_numeric(
                bulk_endmember_df[col],
                errors="coerce",
            ).to_numpy(dtype=float)

            valid = np.isfinite(bulk_T) & np.isfinite(y)

            if valid.sum() == 0:
                vals[col] = np.nan

            elif valid.sum() == 1:
                vals[col] = float(y[valid][0])

            else:
                x_valid = bulk_T[valid]
                y_valid = y[valid]

                order = np.argsort(x_valid)
                x_sorted = x_valid[order]
                y_sorted = y_valid[order]

                if T_eval_C < x_sorted.min() or T_eval_C > x_sorted.max():
                    vals[col] = np.nan
                else:
                    vals[col] = float(
                        np.interp(
                            T_eval_C,
                            x_sorted,
                            y_sorted,
                        )
                    )

        return vals

    # --- helper: RT major minerals -> equivalent endmember proportions ---
    def _rt_row_to_endmembers(row: pd.Series) -> dict[str, float]:
        major_dict = {}

        for col in rt_phase_cols:
            major_name = col.replace("RT_", "", 1)

            if major_name == "glass":
                continue

            value = row.get(col, np.nan)

            if pd.isna(value):
                continue

            major_dict[major_name] = float(value)

        if not major_dict:
            return {}

        endm_raw = major_m_dict_to_endm(
            major_dict,
            drop_glass=False,
        )
        
        endm_raw.pop("glass", None)

        endm_norm = {
            _normalise_name(k): float(v)
            for k, v in endm_raw.items()
        }

        total = sum(v for v in endm_norm.values() if np.isfinite(v))

        if total <= 0:
            return {}

        # Convert from whole-sample mineral wt% style values to solid
        # endmember percentage. This keeps the left axis comparable to the
        # aMELTS bulk solid endmember mol% plot.
        return {
            k: v / total * 100.0
            for k, v in endm_norm.items()
        }

    # --- temperatures used for held/frozen aMELTS states ---
    aMelts_valid_T = bulk_endmember_df[T_col].dropna().astype(float)

    if aMelts_valid_T.empty:
        raise ValueError("bulk_endmember_df contains no valid aMELTS temperatures.")

    lowest_valid_T = float(aMelts_valid_T.min())

    if T_aMelts_min_C is None:
        T_hold_C = lowest_valid_T
    else:
        T_hold_C = max(float(T_aMelts_min_C), lowest_valid_T)

    direction_lower = phase_mass_df[direction_col].astype(str).str.lower()
    cooling_mask = direction_lower == "cooling"

    T_quench_effective = (
        None if T_quench_C is None else float(T_quench_C)
    )

    # --- fill endmember columns row-by-row according to RegTPP state ---
    for idx, row in phase_mass_df.iterrows():
        T_here = float(row[T_col])
        source = str(row.get("phase_source", "")).lower()

        if source == "rt_mineralogy":
            vals = _rt_row_to_endmembers(row)

        elif source == "amelts_min_hold":
            vals = _interp_bulk_endmembers_at_T(T_hold_C)

        elif source == "quenched_from_amelts":
            vals = _interp_bulk_endmembers_at_T(T_quench_effective)

        else:
            vals = _interp_bulk_endmembers_at_T(T_here)

        for col, val in vals.items():
            if col in out.columns:
                out.loc[idx, col] = val

    # Remove endmember columns that were never used.
    used_endmember_cols = [
        c for c in endmember_cols
        if c in out.columns
        and out[c].notna().any()
        and (out[c].fillna(0.0) != 0.0).any()
    ]

    keep_cols = [
        c for c in [
            T_col,
            direction_col,
            "phase_source",
            "cooling_regime",
            "is_quenched",
            "liquid",
            "glass",
        ]
        if c in out.columns
    ]

    out = out[keep_cols + used_endmember_cols].copy()

    if make_plot:
        from p03_io.RegTPP_plot import RegTPP_plot_endmembers
    
        RegTPP_plot_endmembers(
            out,
            title=None,
            legend_bottom=0.30,
            legend_y=0.015,
            figsize=(8, 5),
            legend_ncol=4,
            save_path=plot_path,
            show=show_plot,
        )

    return out


def regTPP_Cp_sensible(
    sample,
    buffer,
    phase_df,
    endmember_phase_df,
    T_col="T_C",
    direction_col="direction",
    make_plot=True,
    plot_path=None,
    show_plot=True,
):
    out = phase_df[[T_col, direction_col]].copy()
    T_C = pd.to_numeric(out[T_col], errors="coerce").to_numpy(dtype=float)

    glass_mass = pd.to_numeric(
        phase_df.get("glass", pd.Series(0.0, index=phase_df.index)),
        errors="coerce",
    ).fillna(0.0)

    liquid_mass = pd.to_numeric(
        phase_df.get("liquid", pd.Series(0.0, index=phase_df.index)),
        errors="coerce",
    ).fillna(0.0)

    non_phase_cols = set(metadata_columns() + ["glass", "liquid"])
    mineral_mass_cols = [
        c for c in phase_df.columns
        if c not in non_phase_cols
        and pd.api.types.is_numeric_dtype(phase_df[c])
    ]

    mineral_mass = phase_df[mineral_mass_cols].apply(
        pd.to_numeric, errors="coerce"
    ).sum(axis=1, skipna=True)

    total_mass = mineral_mass + glass_mass + liquid_mass

    # Glass Cp
    gl_wtpct = sample_ox_comp_to_dict(sample, fe_mode="auto_fe2")
    gl_molpct = wt_to_mol(gl_wtpct)
    Cp_glass = Cp_bulk_glass(gl_molpct, T_C).to_numpy(dtype=float)

    # Mineral Cp from endmember assemblage
    endmember_name_map = {
        _normalise_name(name): name
        for name in mineral_cp_from_wtpct.__globals__["ALL_ENDMEMBER_PROPS"].index
    }

    meta_cols = {
        T_col, direction_col, "phase_source", "cooling_regime",
        "is_quenched", "liquid", "glass",
    }

    endmember_cols = [
        c for c in endmember_phase_df.columns
        if c not in meta_cols
    ]

    Cp_mineral = np.full(len(out), np.nan)

    for i, (_, row) in enumerate(endmember_phase_df.iterrows()):
        molpct_norm = {}

        for col in endmember_cols:
            val = row.get(col, np.nan)
            if pd.isna(val) or float(val) == 0.0:
                continue

            prop_name = endmember_name_map.get(col)
            if prop_name is not None:
                molpct_norm[prop_name] = float(val)

        if molpct_norm:
            wtpct = mol_to_wt_m(molpct_norm)
            Cp_mineral[i] = float(
                mineral_cp_from_wtpct(wtpct, [T_C[i]]).iloc[0]
            )

    # Liquid Cp from aMELTS table
    Cp_liquid_ser = _read_amelts_liquid_cp_mass_specific(sample, buffer)
    Cp_liquid = _interp_series_to_T(Cp_liquid_ser, T_C)

    # Fallback: use glass Cp where liquid Cp is unavailable
    Cp_liquid = np.where(np.isfinite(Cp_liquid), Cp_liquid, Cp_glass)

    # Phase masses as NumPy arrays
    m_mineral = mineral_mass.to_numpy(dtype=float)
    m_glass = glass_mass.to_numpy(dtype=float)
    m_liquid = liquid_mass.to_numpy(dtype=float)
    m_total = total_mass.to_numpy(dtype=float)
    
    # Absent phases contribute zero, even when their Cp is undefined.
    # Missing Cp for a phase that is present remains NaN.
    mineral_contribution = np.where(
        m_mineral == 0.0, 0.0, m_mineral * Cp_mineral
    )
    glass_contribution = np.where(
        m_glass == 0.0, 0.0, m_glass * Cp_glass
    )
    liquid_contribution = np.where(
        m_liquid == 0.0, 0.0, m_liquid * Cp_liquid
    )
    
    # Calculate bulk sensible heat capacity where total mass is positive.
    Cp_bulk = np.full_like(m_total, np.nan, dtype=float)
    np.divide(
        mineral_contribution + glass_contribution + liquid_contribution,
        m_total,
        out=Cp_bulk,
        where=m_total > 0.0,
    )

    out["mass_mineral_g"] = mineral_mass.to_numpy(dtype=float)
    out["mass_glass_g"] = glass_mass.to_numpy(dtype=float)
    out["mass_liquid_g"] = liquid_mass.to_numpy(dtype=float)
    out["Cp_mineral_J_gK"] = Cp_mineral
    out["Cp_glass_J_gK"] = np.where(glass_mass > 0.0, Cp_glass, np.nan)
    out["Cp_liquid_J_gK"] = np.where(liquid_mass > 0.0, Cp_liquid, np.nan)
    out["Cp_bulk_sensible_J_gK"] = Cp_bulk

    if make_plot:
        RegTPP_plot_property(
            out,
            y_cols_left=[
                "Cp_bulk_sensible_J_gK",
                "Cp_mineral_J_gK",
                "Cp_glass_J_gK",
                "Cp_liquid_J_gK",
            ],
            y_cols_right=None,
            title=None,
            ylabel_left="Cp (J/g/K)",
            save_path=plot_path,
            show=show_plot,
            legend_bottom=0.28,
            legend_y=0.015,
            legend_ncol=2,
        )

    return out


def regTPP_enthalpy(
    sample,
    buffer,
    Cp_sensible_df,
    T_aMelts_min_C,
    T_quench_C=None,
    T_col="T_C",
    direction_col="direction",
    Cp_col="Cp_bulk_sensible_J_gK",
    make_plot=True,
    plot_path=None,
    show_plot=True,
):
    out = Cp_sensible_df[[T_col, direction_col, Cp_col]].copy()

    H_raw_ser = _read_aMelts_system_enthalpy_mass_specific(sample, buffer)
    out["H_aMelts_raw_J_g"] = _interp_series_to_T(
        H_raw_ser,
        out[T_col].to_numpy(dtype=float),
    )

    out["H_RegTPP_J_g"] = np.nan

    # Heating branch
    heat_mask = out[direction_col].astype(str).str.lower() == "heating"
    heat = out.loc[heat_mask].sort_values(T_col).copy()

    T_heat = heat[T_col].to_numpy(dtype=float)
    Cp_heat = heat[Cp_col].to_numpy(dtype=float)

    H_heat_sensible = np.zeros(len(heat), dtype=float)

    for i in range(1, len(heat)):
        dT = T_heat[i] - T_heat[i - 1]
        Cp_avg = 0.5 * (Cp_heat[i] + Cp_heat[i - 1])
        H_heat_sensible[i] = H_heat_sensible[i - 1] + Cp_avg * dT

    heat["H_sensible_integrated_J_g"] = H_heat_sensible

    T_switch_heat = heat.loc[
        (heat[T_col] >= T_aMelts_min_C)
        & heat["H_aMelts_raw_J_g"].notna(),
        T_col,
    ].min()
    
    H_sens_switch_heat = np.interp(
        T_switch_heat,
        heat[T_col].to_numpy(dtype=float),
        heat["H_sensible_integrated_J_g"].to_numpy(dtype=float),
    )
    
    H_raw_switch_heat = np.interp(
        T_switch_heat,
        H_raw_ser.index.to_numpy(dtype=float),
        H_raw_ser.to_numpy(dtype=float),
    )

    heat["H_aMelts_shifted_J_g"] = (
        heat["H_aMelts_raw_J_g"]
        - H_raw_switch_heat
        + H_sens_switch_heat
    )

    heat["H_RegTPP_J_g"] = np.where(
        heat[T_col] < T_switch_heat,
        heat["H_sensible_integrated_J_g"],
        heat["H_aMelts_shifted_J_g"],
    )

    out.loc[heat.index, "H_sensible_integrated_J_g"] = heat[
        "H_sensible_integrated_J_g"
    ]
    out.loc[heat.index, "H_aMelts_shifted_J_g"] = heat[
        "H_aMelts_shifted_J_g"
    ]
    out.loc[heat.index, "H_RegTPP_J_g"] = heat["H_RegTPP_J_g"]

    # Cooling branch
    cool_mask = out[direction_col].astype(str).str.lower() == "cooling"
    cool = out.loc[cool_mask].sort_values(T_col, ascending=False).copy()

    if not cool.empty:
        if T_quench_C is None:
            T_switch_cool = T_aMelts_min_C
        else:
            T_switch_cool = max(float(T_quench_C), float(T_aMelts_min_C))

        H_raw_switch_cool = np.interp(
            T_switch_cool,
            H_raw_ser.index.to_numpy(dtype=float),
            H_raw_ser.to_numpy(dtype=float),
        )

        H_sens_switch_heat_for_offset = np.interp(
            T_aMelts_min_C,
            heat[T_col].to_numpy(dtype=float),
            heat["H_sensible_integrated_J_g"].to_numpy(dtype=float),
        )

        H_aMelts_shifted_switch_cool = (
            H_raw_switch_cool
            - H_raw_switch_heat
            + H_sens_switch_heat_for_offset
        )

        cool["H_aMelts_shifted_J_g"] = (
            cool["H_aMelts_raw_J_g"]
            - H_raw_switch_heat
            + H_sens_switch_heat_for_offset
        )

        T_cool = cool[T_col].to_numpy(dtype=float)
        Cp_cool = cool[Cp_col].to_numpy(dtype=float)

        H_cool = cool["H_aMelts_shifted_J_g"].to_numpy(dtype=float)

        # Use the actual last aMELTS row at or below the nominal cooling switch.
        T_switch_cool_nominal = T_switch_cool
        
        T_switch_cool = cool.loc[
            (cool[T_col] >= T_switch_cool_nominal)
            & cool["H_aMelts_raw_J_g"].notna(),
            T_col,
        ].min()
        
        H_raw_switch_cool = np.interp(
            T_switch_cool,
            H_raw_ser.index.to_numpy(dtype=float),
            H_raw_ser.to_numpy(dtype=float),
        )
        
        H_aMelts_shifted_switch_cool = (
            H_raw_switch_cool
            - H_raw_switch_heat
            + H_sens_switch_heat_for_offset
        )
        
        # Integrate downward below the actual cooling switch temperature.
        below_switch = T_cool < T_switch_cool

        if below_switch.any():
            first_below_i = np.where(below_switch)[0][0]

            Cp_switch = np.interp(
                T_switch_cool,
                T_cool[::-1],
                Cp_cool[::-1],
            )
            
            dT = T_cool[first_below_i] - T_switch_cool
            Cp_avg = 0.5 * (Cp_cool[first_below_i] + Cp_switch)
            
            H_cool[first_below_i] = (
                H_aMelts_shifted_switch_cool
                + Cp_avg * dT
            )

            for i in range(first_below_i + 1, len(cool)):
                dT = T_cool[i] - T_cool[i - 1]
                Cp_avg = 0.5 * (Cp_cool[i] + Cp_cool[i - 1])
                H_cool[i] = H_cool[i - 1] + Cp_avg * dT

        cool["H_RegTPP_J_g"] = np.where(
            cool[T_col] < T_switch_cool,
            H_cool,
            cool["H_aMelts_shifted_J_g"],
        )

        cool["H_sensible_integrated_J_g"] = H_cool

        out.loc[cool.index, "H_sensible_integrated_J_g"] = cool[
            "H_sensible_integrated_J_g"
        ]
        out.loc[cool.index, "H_aMelts_shifted_J_g"] = cool[
            "H_aMelts_shifted_J_g"
        ]
        out.loc[cool.index, "H_RegTPP_J_g"] = cool["H_RegTPP_J_g"]

    if make_plot:
        RegTPP_plot_property(
            out,
            y_cols_left=[
                "H_RegTPP_J_g",
                "H_aMelts_shifted_J_g",
            ],
            y_cols_right=None,
            title=None,
            ylabel_left="Enthalpy (J/g)",
            save_path=plot_path,
            show=show_plot,
            legend_bottom=0.25,
            legend_y=0.015,
            legend_ncol=2,
        )

    return out


def _melts_liquid_density_on_path(sample, buffer, T_C, liquid_mass):
    """Read liquid density (g/cm3) from melts-liquid.tbl on the phase path.

    Only positive-mass liquid rows are interpolated, within their temperature
    range. No extrapolation or substitute density is used for actual liquid.
    No-liquid rows use an arithmetic placeholder, masked in output diagnostics.
    """
    T_C = np.asarray(T_C, dtype=float)
    liquid_mass = np.asarray(liquid_mass, dtype=float)
    rho = np.ones_like(T_C)
    active = liquid_mass > 0
    if not np.any(active):
        return rho
    if buffer is None:
        raise ValueError("Pass buffer or rho_liquid_g_cm3 for melt conductivity.")
    path = ROOT / "p02_data" / "raw" / "aMelts" / (
        f"{sample}_{buffer}") / "output" / "melts-liquid.tbl"
    df = pd.read_csv(path)
    required = ["T (C)", "liq mass (gm)", "liq rho (gm/cc)"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing liquid density columns in {path}: {missing}")
    vals = df[required].apply(pd.to_numeric, errors="coerce")
    positive_mass = vals["liq mass (gm)"] > 0
    valid = (np.isfinite(vals["T (C)"])
             & np.isfinite(vals["liq rho (gm/cc)"])
             & (vals["liq rho (gm/cc)"] > 0))
    if np.any(positive_mass & ~valid):
        raise ValueError(f"Invalid density for positive-mass liquid in {path}")
    vals = vals.loc[positive_mass & valid]
    if vals.empty:
        raise ValueError(f"No positive-mass liquid density rows in {path}")
    density = vals.groupby("T (C)")["liq rho (gm/cc)"].mean().sort_index()
    target = T_C[active]
    x = density.index.to_numpy(dtype=float)
    if np.any(target < x.min() - 1e-6) or np.any(target > x.max() + 1e-6):
        raise ValueError("Liquid phase path extends beyond MELTS liquid-density "
                         "temperatures; supply rho_liquid_g_cm3 for held states.")
    rho[active] = np.interp(target, x, density.to_numpy(dtype=float))
    return rho


def regTPP_thermal_properties(
    density_df,
    sample,
    reg_ID,
    env_ID,
    P_litho,
    phase_df,
    use_sintering_growth=True,
    make_plot=False,
    plot_path=None,
    show_plot=True,
    k_liquid_WmK=None,
    rho_liquid_g_cm3=None,
    buffer=None,
    *,
    f_pore=None,
    Y_sc=None,
    epsilon=None,
    Gamma_scale=1.0,
):
    """
    Calculate thermal properties using the Wood conductivity model.

    This wrapper uses the density and temperature evolution already calculated
    by RegTPP, rather than regenerating phase or density information.
    phase_df is phase_simple_df from regTPP_phase(), in the same row order as
    density_df. Heating and cooling are kept separate, including repeated T.

    The remaining mineral/glass conductivity uses their evolving volume ratio,
    retaining the existing starting mineral composition/property models.
    Melt is included with the liquid-continuous Maxwell-Eucken equation before
    Wood accounts for pores and contacts. Default melt conductivity is 1.5 W/mK.
    This is passed explicitly as cond_prop_dict["k"]; s_prop_dict is not modified.
    Liquid density is read directly from melts-liquid.tbl, liq rho (gm/cc).
    buffer identifies the MELTS run unless liquid density is supplied.
    k_liquid_WmK and rho_liquid_g_cm3 may be scalars or row-aligned arrays.
    f_pore, Y_sc and epsilon optionally override Wood's pore-size factor,
    solid-continuity factor and emissivity. Gamma_scale multiplies the
    calculated grain surface energy for this run.
    """

    T_C = density_df["T_C"].to_numpy()

    g_prop_dict = get_gas_props(env_ID)
    p_prop_dict = get_particle_props(reg_ID)

    earth_atmos = (
        g_prop_dict["P_mbar"] > 10.0
        and g_prop_dict["gas_ID"] == "N2"
    )

    s_prop_dict = get_solid_props(
        sample=sample,
        T_C=T_C,
        earth_atmos=earth_atmos,
    )

    # Validate row alignment rather than joining on temperature alone: the
    # path contains the same temperatures on heating and cooling.
    if len(phase_df) != len(density_df):
        raise ValueError("phase_df and density_df must have the same row count.")
    if not np.array_equal(phase_df["T_C"].to_numpy(dtype=float), T_C):
        raise ValueError("phase_df temperatures must align with density_df.")
    if not np.array_equal(phase_df["direction"].to_numpy(),
                          density_df["direction"].to_numpy()):
        raise ValueError("phase_df directions must align with density_df.")

    phase_cols = get_phase_cols(phase_df)
    # Missing phase entries denote an absent phase in the RegTPP phase path.
    masses = phase_df[phase_cols].apply(pd.to_numeric, errors="raise").fillna(0.0)
    liquid_cols = [c for c in phase_cols if "liquid" in c.lower()]
    glass_cols = [c for c in phase_cols if "glass" in c.lower()]
    mineral_cols = [c for c in phase_cols
                    if c not in liquid_cols + glass_cols]
    mineral_props = get_mineral_props(sample, T_C)
    glass_props = get_glass_props(sample, T_C)
    liquid_mass = masses[liquid_cols].sum(axis=1, skipna=False).to_numpy()
    if rho_liquid_g_cm3 is None:
        rho_liquid_g_cm3 = _melts_liquid_density_on_path(
            sample, buffer, T_C, liquid_mass)
    condensed = condensed_conductivity(
        k_mineral=np.asarray(mineral_props["k"], dtype=float),
        k_glass=np.asarray(glass_props["k"], dtype=float),
        k_liquid=k_melt() if k_liquid_WmK is None else k_liquid_WmK,
        mass_mineral=masses[mineral_cols].sum(axis=1, skipna=False).to_numpy(),
        mass_glass=masses[glass_cols].sum(axis=1, skipna=False).to_numpy(),
        mass_liquid=liquid_mass,
        rho_mineral=np.asarray(mineral_props["rho"], dtype=float),
        rho_glass=np.asarray(glass_props["rho"], dtype=float),
        rho_liquid=rho_liquid_g_cm3,
    )
    # Separate effective-medium properties from the original solid properties.
    cond_prop_dict = {"k": condensed["k_condensed_WmK"]}

    thermal_df = wood_keff_vs_T(
        cond_prop_dict=cond_prop_dict,
        s_prop_dict=s_prop_dict,
        g_prop_dict=g_prop_dict,
        p_prop_dict=p_prop_dict,
        T_C=T_C,
        P_litho=P_litho,
        rho_bulk=density_df["rho_bulk_g_cm3"],
        rho_dense_solid=density_df["rho_dense_solid_g_cm3"],
        use_sintering_growth=use_sintering_growth,
        rho_rel0=density_df["rho_rel0_RT"].iloc[0],
        f_pore=f_pore,
        Y_sc=Y_sc,
        epsilon=epsilon,
        Gamma_scale=Gamma_scale,
    )

    for name, values in condensed.items():
        thermal_df[name] = values
    thermal_df["rho_liquid_g_cm3"] = np.where(
        liquid_mass > 0, rho_liquid_g_cm3, np.nan)
    thermal_df["direction"] = density_df["direction"].values
    
    if make_plot:
        RegTPP_plot_property(
            thermal_df,
            y_cols_left=[
                "kg_WmK",
                "kr_WmK",
                "k_condensed_WmK",
                "keff_WmK",
            ],
            title=None,
            ylabel_left="Thermal conductivity (W/mK)",
            save_path=plot_path,
            show=show_plot,
            legend_ncol=4,
            plot_order=[
                "kg_WmK",
                "kr_WmK",
                "k_condensed_WmK",
                "keff_WmK",
            ],
        )

    return thermal_df


def regTPP_contact_angle(
    viscosity_df: pd.DataFrame,
    sample: str,
    output_folder: str | Path | None = None,
    T_col: str = "T_C",
    viscosity_col: str = CONTACT_ANGLE_VISCOSITY_COLUMN,
    direction_col: str = "direction",
    log10_eta90_logPas: float = CONTACT_ANGLE_LOG10_ETA90_LOGPAS,
    b_per_C: float = CONTACT_ANGLE_B_PER_C,
    theta_inf_deg: float = CONTACT_ANGLE_THETA_INF_DEG,
    T_quench_C: float | None = None,
    make_plot: bool = True,
    plot_path: str | Path | None = None,
    show_plot: bool = True,
) -> pd.DataFrame:
    """Predict contact angle with optional freezing below T_quench_C."""

    from p05_models.contact_angle_predictive import (
        contact_angle_from_viscosity_df,
    )

    output_folder = Path(output_folder) if output_folder is not None else None
    if output_folder is not None:
        output_folder.mkdir(parents=True, exist_ok=True)

    contact_angle_df = contact_angle_from_viscosity_df(
        viscosity_df=viscosity_df,
        sample=sample,
        T_col=T_col,
        viscosity_col=viscosity_col,
        direction_col=direction_col,
        log10_eta90_logPas=log10_eta90_logPas,
        b_per_C=b_per_C,
        theta_inf_deg=theta_inf_deg,
        T_quench_C=T_quench_C,
    )

    if output_folder is not None:
        contact_angle_df.to_csv(
            output_folder / f"{sample}_contact_angle.csv",
            index=False,
        )

    if make_plot:
        if plot_path is None and output_folder is not None:
            plot_path = output_folder / f"{sample}_contact_angle.png"

        RegTPP_plot_property(
            df=contact_angle_df,
            y_cols_left=["contact_angle_deg"],
            y_cols_right=[],
            title=None,
            ylabel_left="Contact angle (°)",
            save_path=plot_path,
            show=show_plot,
            legend_ncol=1,
            plot_order=["contact_angle_deg"],
        )

    return contact_angle_df


def interp_aMelts_phases_to_path(
    phase_mass_df: pd.DataFrame,
    T_C,
    temperature_col: str = "Temperature",
) -> pd.DataFrame:
    """
    Interpolate aMELTS phase masses/percentages onto a full heating+cooling
    temperature path.

    Assumes no hysteresis until later quench handling is applied.
    """

    # --- prepare aMELTS table ---
    df = phase_mass_df.copy()

    if temperature_col in df.columns:
        df[temperature_col] = pd.to_numeric(df[temperature_col], errors="coerce")
        df = df.dropna(subset=[temperature_col]).copy()
        df = df.set_index(temperature_col)

    df.index = pd.to_numeric(df.index, errors="coerce")
    df = df[df.index.notna()].copy()

    df = df.sort_index()
    df = df.groupby(df.index).mean()

    # remove non-phase columns
    non_phase_cols = ["index", "Pressure", "Temperature", "T_C"]
    phase_cols = [c for c in df.columns if c not in non_phase_cols]

    df = df[phase_cols].apply(pd.to_numeric, errors="coerce")

    # --- create full path dataframe ---
    path_df = pd.DataFrame({"T_C": np.asarray(T_C, dtype=float)})

    # Label heating/cooling based on turning point.
    i_peak = path_df["T_C"].idxmax()
    path_df["direction"] = "heating"
    path_df.loc[i_peak + 1:, "direction"] = "cooling"

    # Metadata columns used by later property orchestrators.
    path_df["phase_source"] = "aMELTS_equilibrium"
    path_df["is_quenched"] = False

    # --- interpolate ---
    interp_index = path_df["T_C"].to_numpy()

    interp_data = {}
    for col in phase_cols:
        interp_data[col] = np.interp(
            interp_index,
            df.index.to_numpy(),
            df[col].to_numpy(),
            left=np.nan,
            right=np.nan,
        )

    interp_df = pd.DataFrame(interp_data)

    out = pd.concat([path_df, interp_df], axis=1)

    return out


def interpolate_phase_row_at_T(
    df: pd.DataFrame,
    phase_cols: list,
    T_target_C: float,
    T_col: str = "T_C",
) -> pd.Series:
    """Return interpolated phase contents at a target temperature."""

    T = df[T_col].astype(float).to_numpy()
    out = {}

    for col in phase_cols:
        y = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(T) & np.isfinite(y)

        if valid.sum() == 0:
            out[col] = np.nan
        elif valid.sum() == 1:
            out[col] = y[valid][0]
        else:
            # np.interp requires increasing x.
            x_valid = T[valid]
            y_valid = y[valid]
            order = np.argsort(x_valid)
            x_sorted = x_valid[order]
            y_sorted = y_valid[order]
            
            T_eval = np.clip(
                T_target_C,
                x_sorted.min(),
                x_sorted.max(),
            )
            
            out[col] = np.interp(
                T_eval,
                x_sorted,
                y_sorted,
            )

    return pd.Series(out, dtype=float)


def apply_aMelts_min_temperature_hold(
    phase_mass_df: pd.DataFrame,
    T_aMelts_min_C: float | None,
    T_col: str = "T_C",
    direction_col: str = "direction",
) -> pd.DataFrame:
    """
    Hold aMELTS phase contents constant below T_aMelts_min_C on cooling only.

    If T_aMelts_min_C is None, the final valid aMELTS assemblage is continued
    automatically down to lower temperatures.

    Heating below T_aMelts_min_C is handled separately by add_low_T_RT_columns(),
    which substitutes the measured RT mineralogy/glass evolution. This function
    therefore deliberately does not modify the heating branch.
    """

    out = phase_mass_df.copy()
    T = out[T_col].astype(float)
    direction = out[direction_col].astype(str).str.lower()

    aMelts_phase_cols = get_phase_cols(out, include_RT=False)
    cooling_mask = direction == "cooling"

    # Find actual valid aMELTS rows on the cooling branch.
    valid_rows = cooling_mask & out[aMelts_phase_cols].notna().any(axis=1)

    if not valid_rows.any():
        return out

    lowest_valid_T = T.loc[valid_rows].min()

    if T_aMelts_min_C is None:
        # Automatic mode: only continue the final valid aMELTS assemblage
        # where the requested cooling path extends below the aMELTS output.
        T_hold_C = lowest_valid_T
    else:
        # User-defined mode: hold from the user-defined reliability limit.
        # If the user enters a value below the actual aMELTS output range,
        # use the actual lowest valid aMELTS temperature to prevent NaNs.
        T_hold_C = max(float(T_aMelts_min_C), lowest_valid_T)

    hold_row = interpolate_phase_row_at_T(
        df=out,
        phase_cols=aMelts_phase_cols,
        T_target_C=T_hold_C,
        T_col=T_col,
    )

    hold_mask = cooling_mask & (T <= T_hold_C)

    if hold_mask.any():
        out.loc[hold_mask, aMelts_phase_cols] = hold_row[
            aMelts_phase_cols
        ].to_numpy()
        out.loc[hold_mask, "phase_source"] = "aMELTS_min_hold"

    return out


def apply_cooling_branch_phase_limits(
    phase_mass_df: pd.DataFrame,
    T_aMelts_min_C: float | None,
    T_quench_C: float | None,
) -> pd.DataFrame:
    """
    Apply cooling-branch phase-history limits before simplification.

    This wrapper makes the workflow explicit:
        1. Continue/hold low-temperature aMELTS assemblage on cooling.
        2. Apply quench/freeze logic when T_quench_C is specified.

    The simplified dataframe should always be generated after this function.
    """

    out = apply_aMelts_min_temperature_hold(
        phase_mass_df=phase_mass_df,
        T_aMelts_min_C=T_aMelts_min_C,
    )

    out = apply_quench_to_cooling_branch(
        phase_mass_df=out,
        T_quench_C=T_quench_C,
    )

    return out


def validate_T_quench_C(
    T_quench_C: float | None,
    temperature_path_C,
) -> float | None:
    """Normalise T_quench_C and reject values above the peak temperature."""

    if T_quench_C is None or pd.isna(T_quench_C):
        return None

    T_quench_C = float(T_quench_C)
    temperatures = pd.to_numeric(
        pd.Series(temperature_path_C),
        errors="coerce",
    ).dropna()

    if temperatures.empty:
        raise ValueError("The temperature path contains no finite values.")

    max_temperature_C = float(temperatures.max())
    if T_quench_C > max_temperature_C:
        raise ValueError(
            f"T_quench_C ({T_quench_C:g} Â°C) exceeds the maximum heating "
            f"temperature ({max_temperature_C:g} Â°C)."
        )

    return T_quench_C


def apply_quench_to_cooling_branch(
    phase_mass_df: pd.DataFrame,
    T_quench_C: float | None,
    T_col: str = "T_C",
    direction_col: str = "direction",
    quench_glass_col: str = "quench_glass",
) -> pd.DataFrame:
    """
    Freeze the cooling assemblage at and below T_quench_C.

    If T_quench_C is None, slow/equilibrium cooling is retained throughout.
    If a quench temperature is supplied, the assemblage at that exact
    temperature is interpolated, remaining liquid is converted to quench
    glass, and the resulting state is held at lower temperatures.
    """

    out = phase_mass_df.copy()
    out["T_quench_C"] = T_quench_C

    if T_quench_C is None or pd.isna(T_quench_C):
        out["cooling_regime"] = "slow_cooling"
        return out

    out["cooling_regime"] = "quench"

    T = out[T_col].astype(float)
    direction = out[direction_col].astype(str).str.lower()
    cooling_mask = direction == "cooling"

    if not cooling_mask.any():
        return out

    T_quench_effective = float(T_quench_C)

    quench_mask = cooling_mask & (T <= T_quench_effective)

    if not quench_mask.any():
        return out

    aMelts_phase_cols = get_phase_cols(out, include_RT=False)

    if quench_glass_col not in out.columns:
        out[quench_glass_col] = 0.0
        aMelts_phase_cols.append(quench_glass_col)

    freeze_row = interpolate_phase_row_at_T(
        df=out.loc[cooling_mask].copy(),
        phase_cols=[c for c in aMelts_phase_cols if c != quench_glass_col],
        T_target_C=T_quench_effective,
        T_col=T_col,
    )

    liquid_cols = get_liquid_cols(out)
    liquid_mass = float(freeze_row.reindex(liquid_cols).fillna(0.0).sum())

    freeze_row[quench_glass_col] = liquid_mass
    for col in liquid_cols:
        freeze_row[col] = 0.0

    # Broadcast the frozen assemblage onto the quenched part of the cooling path.
    for col in aMelts_phase_cols:
        if col not in out.columns:
            out[col] = np.nan
        out.loc[quench_mask, col] = freeze_row.get(col, np.nan)

    out.loc[quench_mask, "phase_source"] = "quenched_from_aMELTS"
    out.loc[quench_mask, "is_quenched"] = True

    return out


def add_low_T_RT_columns(
    phase_mass_df: pd.DataFrame,
    RT_min_dict: dict,
    T_cryst_C: float,
    dT_cryst_C: float = 50.0,
    T_aMelts_min_C: float | None = None,
    T_col: str = "T_C",
    direction_col: str = "direction",
    prefix: str = "RT_",
) -> pd.DataFrame:
    """
    Add room-temperature mineralogy columns on the heating branch.

    Glass decreases according to the crystallisation model. The remaining RT
    minerals are renormalised upward as glass is lost.

    RT_* values are used through glass crystallisation and any low-temperature
    gap before the first valid aMELTS result. If T_aMelts_min_C is supplied,
    the RT_* assemblage is extended up to that temperature on the heating
    branch.
    """

    out = phase_mass_df.copy()

    T = out[T_col].astype(float)
    direction = out[direction_col].astype(str).str.lower()
    heating_mask = direction == "heating"

    aMelts_phase_cols = get_phase_cols(out, include_RT=False)

    # Heating-branch handover logic. If T_aMelts_min_C is supplied, RT_* is
    # extended to that limit; otherwise use the first valid aMELTS row.
    aMelts_valid_mask = heating_mask & out[aMelts_phase_cols].notna().any(axis=1)

    if aMelts_valid_mask.any():
        T_first_aMelts = T.loc[aMelts_valid_mask].min()
    else:
        T_first_aMelts = T_cryst_C

    T_rt_end_candidates = [T_first_aMelts, T_cryst_C + 0.5 * dT_cryst_C]
    if T_aMelts_min_C is not None:
        T_rt_end_candidates.append(float(T_aMelts_min_C))

    T_rt_end = max(T_rt_end_candidates)
    rt_mask = heating_mask & (T <= T_rt_end)

    # Create RT_* columns.
    for key in RT_min_dict.keys():
        out[f"{prefix}{key}"] = np.nan

    glass_0 = float(RT_min_dict.get("glass", 0.0))
    mineral_keys = [key for key in RT_min_dict.keys() if key != "glass"]

    remaining_total_0 = 100.0 - glass_0
    if remaining_total_0 <= 0:
        remaining_total_0 = 1.0

    # Glass crystallisation ramp.
    # w_glass is the fraction of the original glass remaining. It follows the
    # Matusita-type S-curve defined in p05_models/crst_glass.py.
    w_glass = glass_remaining_fraction(
        T_C=T,
        T_c_C=T_cryst_C,
        dT_cryst_C=dT_cryst_C,
    )

    glass_current = glass_0 * w_glass

    out.loc[rt_mask, f"{prefix}glass"] = glass_current.loc[rt_mask]

    # Minerals increase to compensate for glass loss.
    scale = (100.0 - glass_current) / remaining_total_0

    for key in mineral_keys:
        original_value = float(RT_min_dict[key])
        out.loc[rt_mask, f"{prefix}{key}"] = original_value * scale.loc[rt_mask]

    # Clear aMELTS where RT_* is being used.
    out.loc[rt_mask, aMelts_phase_cols] = np.nan
    out.loc[rt_mask, "phase_source"] = "RT_mineralogy"

    return out

# RegTPP_density HELPERS
# ----------------------

def read_aMelts_system_density(
    system_main_tbl_path: str | Path,
) -> pd.Series:
    """
    Read aMELTS System_main_tbl.txt and return dense-system density.

    aMELTS reports system mass and volume in the System_main table. Their
    ratio is the dense system density in g/cm3 on the aMELTS temperature grid.
    This is used as the zero-porosity density once the workflow has moved from
    the RT mineral/glass approximation into the aMELTS regime.
    """

    system_main_tbl_path = Path(system_main_tbl_path)

    if not system_main_tbl_path.exists():
        raise FileNotFoundError(
            f"Could not find aMELTS system table: {system_main_tbl_path}"
        )

    df = pd.read_csv(
        system_main_tbl_path,
        skiprows=3,
        sep=r"\s+",
        na_values=["---", "n/a"],
    )

    required_cols = ["Temperature", "mass", "V"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing columns in {system_main_tbl_path}: {missing}"
        )

    T = pd.to_numeric(df["Temperature"], errors="coerce")
    mass = pd.to_numeric(df["mass"], errors="coerce")
    volume = pd.to_numeric(df["V"], errors="coerce")

    rho = mass / volume
    valid = np.isfinite(T) & np.isfinite(rho) & (rho > 0)

    rho = pd.Series(
        rho.loc[valid].to_numpy(dtype=float),
        index=pd.Index(T.loc[valid].to_numpy(dtype=float), name="T_C"),
        name="rho_aMelts_system_g_cm3",
    )

    if rho.empty:
        raise ValueError(
            f"No valid system density values found in {system_main_tbl_path}"
        )

    rho = rho.sort_index()
    if rho.index.has_duplicates:
        rho = rho.groupby(level=0).first()

    return rho

def mineral_density_from_endmember_molpct_series(
    endmember_df: pd.DataFrame,
    T_C: pd.Series,
    skip_cols: set,
    print_missing: bool = True,
) -> pd.Series:
    """
    Calculate mineral density from endmember mol% columns row-by-row.

    Missing endmembers or missing volume coefficients are skipped.
    The remaining endmembers are renormalised to 100 mol%.
    """

    from p05_models.density_mineral import ALL_ENDMEMBER_PROPS
    from p03_io.aMelts_phase_endmember_df import _normalise_name

    prop_lookup = {
        _normalise_name(idx): idx
        for idx in ALL_ENDMEMBER_PROPS.index
    }

    endm_cols = [
        c for c in endmember_df.columns
        if c not in skip_cols
        and pd.api.types.is_numeric_dtype(endmember_df[c])
    ]

    rho_vals = []
    missing_records = []

    for row_i, (_, row) in enumerate(endmember_df.iterrows()):
        T_here = float(T_C.iloc[row_i])
        dT = T_here - 25.0

        M_bar = 0.0
        V_bar = 0.0
        total_molpct_used = 0.0

        for col in endm_cols:
            molpct = row[col]

            if pd.isna(molpct) or float(molpct) == 0.0:
                continue

            col_norm = _normalise_name(col)

            if col_norm not in prop_lookup:
                missing_records.append((col, "not found", float(molpct)))
                continue

            prop_name = prop_lookup[col_norm]
            prop_row = ALL_ENDMEMBER_PROPS.loc[prop_name]

            required = ["gfw", "Vr", "v_i3", "v_i4"]
            missing_required = [
                r for r in required
                if r not in prop_row.index or pd.isna(prop_row[r])
            ]

            if missing_required:
                missing_records.append(
                    (col, f"missing {missing_required}", float(molpct))
                )
                continue

            X_i = float(molpct)
            gfw = float(prop_row["gfw"])
            Vr_cm3 = float(prop_row["Vr"]) * 10.0
            v_i3 = float(prop_row["v_i3"])
            v_i4 = float(prop_row["v_i4"])

            V_i = Vr_cm3 * (1.0 + v_i3 * dT + v_i4 * dT**2)

            M_bar += X_i * gfw
            V_bar += X_i * V_i
            total_molpct_used += X_i

        if total_molpct_used <= 0.0 or V_bar <= 0.0:
            rho_vals.append(np.nan)
        else:
            # Divide by total_molpct_used so skipped endmembers are renormalised.
            rho_vals.append(M_bar / V_bar)

    if print_missing and missing_records:
        missing_df = pd.DataFrame(
            missing_records,
            columns=["endmember", "reason", "molpct"],
        )

        missing_summary = (
            missing_df
            .groupby(["endmember", "reason"], as_index=False)["molpct"]
            .sum()
            .sort_values("molpct", ascending=False)
        )

        print("\nEndmembers skipped in cooling density calculation:")
        print(missing_summary.to_string(index=False))

    return pd.Series(
        rho_vals,
        index=pd.Index(T_C.astype(float), name="T_C"),
        name="rho_m_endmember_cooling_g_cm3",
    )


# RegTPP_sensible_Cp HELPERS
# ----------------------
def _read_amelts_liquid_cp_mass_specific(sample, buffer):
    tbl_path = (
        ROOT / "p02_data" / "raw" / "aMelts"
        / f"{sample}_{buffer}" / "output" / "melts-liquid.tbl"
    )

    if not tbl_path.exists():
        print(f"WARNING: aMELTS liquid table not found: {tbl_path}")
        return pd.Series(dtype=float)

    df = pd.read_csv(tbl_path)

    T = pd.to_numeric(df["T (C)"], errors="coerce")
    cp_total = pd.to_numeric(df["liq Cp (J/K)"], errors="coerce")
    mass = pd.to_numeric(df["liq mass (gm)"], errors="coerce")

    cp_mass = cp_total / mass
    cp_mass = cp_mass.where(mass > 0.0)

    ser = pd.Series(cp_mass.to_numpy(dtype=float), index=T.to_numpy(dtype=float))
    ser = ser.replace([np.inf, -np.inf], np.nan).dropna()
    return ser.groupby(level=0).mean().sort_index()


def _interp_series_to_T(series, T_C):
    T_C = np.asarray(T_C, dtype=float)
    out = np.full_like(T_C, np.nan, dtype=float)

    if series is None or series.empty:
        return out

    x = series.index.to_numpy(dtype=float)
    y = series.to_numpy(dtype=float)

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    inside = (T_C >= x.min()) & (T_C <= x.max())
    out[inside] = np.interp(T_C[inside], x, y)

    return out

# regTPP_enthalpy() helpers
# -------------------------

def _read_aMelts_system_enthalpy_mass_specific(sample, buffer):
    tbl_path = (
        ROOT / "p02_data" / "raw" / "aMelts"
        / f"{sample}_{buffer}" / "output" / "System_main_tbl.txt"
    )

    if not tbl_path.exists():
        print(f"WARNING: aMELTS system table not found: {tbl_path}")
        return pd.Series(dtype=float)

    df = pd.read_csv(
        tbl_path,
        skiprows=3,
        sep=r"\s+",
        na_values=["---", "n/a"],
    )

    T = pd.to_numeric(df["Temperature"], errors="coerce")
    H = pd.to_numeric(df["H"], errors="coerce")
    mass = pd.to_numeric(df["mass"], errors="coerce")

    H_mass = H / mass
    H_mass = H_mass.where(mass > 0.0)

    ser = pd.Series(
        H_mass.to_numpy(dtype=float),
        index=T.to_numpy(dtype=float),
    )

    ser = ser.replace([np.inf, -np.inf], np.nan).dropna()
    return ser.groupby(level=0).mean().sort_index()

# Main as test
# ------------

if __name__ == "__main__":

    from p06_workflows.get_l_viscs import get_l_viscs

    # Test inputs
    # -----------
    sample = "LMS-1"
    buffer = "FMQ"
    aMelts_ID = f"{sample}_{buffer}"

    # User-supplied initial granular bulk density. relative density calculated
    # from this is held constant up to the onset of liquid-assisted emperical 
    # densification.
    rho_bulk_RT_g_cm3 = 1.55

    # User-controlled phase-history inputs. Define these once and pass them
    # through the workflow so phase assemblage and density remain consistent.
    T_aMelts_min_C = 875
    T_quench_C = None

    # Temperature path for direct execution test
    T_C_heat = np.arange(25, 1601, 1)
    T_C_cool = np.arange(1600, 24, -1)
    T_C = np.concatenate([T_C_heat, T_C_cool])

    phase_df, phase_simple_df = regTPP_phase(
        sample=sample,
        buffer=buffer,
        T_C=T_C,
        T_aMelts_min_C=T_aMelts_min_C,
        T_quench_C=T_quench_C,
        make_plot=True,
    )

    # Liquid viscosity on the heating path. The density function interpolates
    # this onto the phase dataframe temperature grid.
    l_viscs = get_l_viscs(
        aMelts_ID=aMelts_ID,
        T_C=T_C_heat,
        sample=sample,
        glass_wt_pct=0.0,
    )
    
    l_visc_logPas = l_viscs[f"l_visc_{DEFAULT_LIQUID_VISC_MODEL}"]

    density_df = regTPP_density_to_full_density(
        sample=sample,
        phase_df=phase_simple_df,
        l_visc_logPas=l_visc_logPas,
        rho_bulk_RT_g_cm3=rho_bulk_RT_g_cm3,
        buffer=buffer,
        T_aMelts_min_C=T_aMelts_min_C,
        T_quench_C=T_quench_C,
        make_plot=True,
        plot_path=ROOT / "p06_workflows" / f"RegTPP_density_to_full_density_{sample}_{buffer}.png",
        show_plot=True,
    )

    print("\nDensity-to-full-density test")
    print("----------------------------")
    print(f"sample                 = {sample}")
    print(f"buffer                 = {buffer}")
    print(f"rho_bulk_RT_g_cm3      = {rho_bulk_RT_g_cm3:.4f}")
    print(f"rho_dense_RT_g_cm3     = {density_df['rho_dense_solid_g_cm3'].iloc[0]:.4f}")
    print(f"rho_rel0_RT            = {density_df['rho_rel0_RT'].iloc[0]:.4f}")
    print(f"T_onset_C              = {density_df['T_onset'].iloc[0]:.1f}")
    print(f"T_full_C               = {density_df['T_full'].iloc[0]:.1f}")
