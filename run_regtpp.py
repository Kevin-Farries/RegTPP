"""Run alphaMELTS and the RegTPP workflow from one Excel row.

Run from the project root: python run_regtpp.py --run-id run_75
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PARAMETERS = ROOT / "run_parameters.xlsx"
OUTPUT_DIR = ROOT / "outputs"


def optional(value, default=None):
    return default if pd.isna(value) or str(value).strip().lower() in ("", "none") else value


def load_row(run_id):
    table = pd.read_excel(PARAMETERS, sheet_name="Runs", index_col="run_ID")
    if not table.index.is_unique:
        raise ValueError("Duplicate run_ID values in run_parameters.xlsx")
    if run_id not in table.index:
        raise ValueError(f"Unknown run_ID {run_id!r}; available: {', '.join(map(str, table.index))}")
    return table.loc[run_id]


def apply_settings(params_run):
    """Apply optional per-run settings before importing the model modules."""
    import ast
    import p01_config.model_settings as settings
    source = ast.parse(Path(settings.__file__).read_text(encoding="utf-8-sig"))
    known = {target.id for statement in source.body if isinstance(statement, ast.Assign)
             for target in statement.targets if isinstance(target, ast.Name)}
    for key in known:
        if key in params_run.index:
            value = optional(params_run[key])
            if value is not None:
                previous = getattr(settings, key)
                if isinstance(previous, bool):
                    if isinstance(value, str):
                        if value.strip().lower() not in ("true", "false", "yes", "no", "1", "0"):
                            raise ValueError(f"{key}: expected true or false")
                        value = value.strip().lower() in ("true", "yes", "1")
                    else:
                        value = bool(value)
                elif isinstance(previous, float):
                    value = float(value)
                elif isinstance(previous, int):
                    value = int(value)
                else:
                    value = str(value)
                setattr(settings, key, value)
                print(f"Setting override: {key} = {value}")


def run(run_ID, *, skip_melts=False, show_plots=False):
    params_run = load_row(run_ID)
    sample = str(params_run["sample"]).strip()
    buffer = str(params_run["buffer"]).strip()
    aMelts_ID = f"{sample}_{buffer}"
    experiment_ID = str(params_run["experiment_ID"]).strip()
    if experiment_ID != aMelts_ID:
        raise ValueError(f"{run_ID}: experiment_ID must be {aMelts_ID!r}; got {experiment_ID!r}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    apply_settings(params_run)

    # Import after overrides so modules using imported constants see this run's values.
    from p03_io.RegTPP_plot import RegTPP_plot_summary
    from p03_io.aMelts_run_to_melts import run_to_aMelts_input
    from p06_workflows.RegTPP_main import (
        regTPP_phase, regTPP_bulk_endmember_phase, regTPP_viscosity,
        regTPP_density_to_full_density_endmember_cooling, regTPP_Cp_sensible,
        regTPP_enthalpy, regTPP_thermal_properties, regTPP_contact_angle,
    )
    if not skip_melts:
        run_to_aMelts_input(params_run, run_alphamelts=True, show_output=True)
    else:
        phase_file = ROOT / "p02_data/raw/aMelts" / aMelts_ID / "output/Phase_mass_tbl.txt"
        if not phase_file.exists():
            raise FileNotFoundError(f"Missing {phase_file}; run alphaMELTS first.")
    out_suffix = str(optional(params_run.get("out_suffix", None), "")).strip()
    output_ID = f"{aMelts_ID}_{out_suffix}" if out_suffix else aMelts_ID
    rho_bulk_RT_g_cm3 = float(params_run["rho_bulk"])
    T_aMelts_min_C = float(optional(params_run.get("T_aMelts_min_C", None), 875))
    T_quench_C = optional(params_run.get("T_quench_C", None))
    T_quench_C = float(T_quench_C) if T_quench_C is not None else None
    defaults = pd.Series({"T_min": 25.0, "T_max": 1600.0, "step": 1.0})
    values = params_run.reindex(defaults.index).astype(float).fillna(defaults)
    T_min, T_max, step = values
    if not np.isfinite([T_min, T_max, step]).all() or T_min >= T_max or step <= 0:
        raise ValueError(f"{run_ID}: require finite T_min < T_max and positive step")
    T_C_heat = np.arange(T_min, T_max, step)
    T_C_heat = np.append(T_C_heat[T_C_heat < T_max], T_max)
    T_C = np.concatenate([T_C_heat, T_C_heat[::-1]])
    wood_overrides = params_run.reindex(["f_pore", "Y_sc", "epsilon", "Gamma_scale"]).dropna().to_dict()

    phase_df, phase_simple_df = regTPP_phase(
        sample=sample,
        buffer=buffer,
        T_C=T_C,
        T_aMelts_min_C=T_aMelts_min_C,
        T_quench_C=T_quench_C,
        make_plot=True,
        plot_path=OUTPUT_DIR / f"{output_ID}_phase.png",
        plot_path_simple=OUTPUT_DIR / f"{output_ID}_phase_simple.png",
        show_plot=show_plots,
    )

    endmember_phase_df = regTPP_bulk_endmember_phase(
        sample=sample,
        buffer=buffer,
        phase_mass_df=phase_df,
        phase_simple_df=phase_simple_df,
        T_aMelts_min_C=T_aMelts_min_C,
        T_quench_C=T_quench_C,
        make_plot=True,
        plot_path=OUTPUT_DIR / f"{output_ID}_endmember_phase.png",
        show_plot=show_plots,
    )

    # Liquid and suspension viscosity on the heating/cooling path.
    # The density function consumes this dataframe rather than recalculating
    # viscosity. The default liquid-viscosity formulation is defined by
    # DEFAULT_LIQUID_VISC_MODEL in p01_config/model_settings.py.
    # The empirical densification parameters were calibrated using Sehlke.
    viscosity_df = regTPP_viscosity(
        sample=sample,
        buffer=buffer,
        phase_df=phase_simple_df,
        make_plot=True,
        plot_path=OUTPUT_DIR / f"{output_ID}_viscosity.png",
        show_plot=show_plots,
    )

    # P, eta_full_logPas, and liquid_onset_min are omitted here so that the
    # calibrated defaults owned by p05_models.densif_empirical are used.
    density_df = regTPP_density_to_full_density_endmember_cooling(
        sample=sample,
        phase_df=phase_simple_df,
        endmember_phase_df=endmember_phase_df,
        viscosity_df=viscosity_df,
        rho_bulk_RT_g_cm3=rho_bulk_RT_g_cm3,
        buffer=buffer,
        T_aMelts_min_C=T_aMelts_min_C,
        T_quench_C=T_quench_C,
        make_plot=True,
        plot_path=OUTPUT_DIR / f"{output_ID}_density.png",
        show_plot=show_plots,
    )


    heat_capacity_df = regTPP_Cp_sensible(
        sample=sample,
        buffer=buffer,
        phase_df=phase_simple_df,
        endmember_phase_df=endmember_phase_df,
        make_plot=True,
        plot_path=OUTPUT_DIR / f"{output_ID}_Cp_sensible.png",
        show_plot=show_plots,
    )

    enthalpy_df = regTPP_enthalpy(
        sample=sample,
        buffer=buffer,
        Cp_sensible_df=heat_capacity_df,
        T_aMelts_min_C=T_aMelts_min_C,
        T_quench_C=T_quench_C,
        make_plot=True,
        plot_path=OUTPUT_DIR / f"{output_ID}_enthalpy.png",
        show_plot=show_plots,
    )

    thermal_df = regTPP_thermal_properties(
        density_df=density_df,
        phase_df=phase_simple_df,
        buffer=buffer,
        sample=sample,
        reg_ID=params_run["reg_ID"],
        env_ID=params_run["env_ID"],
        P_litho=0,
        use_sintering_growth=True,
        make_plot=True,
        plot_path=OUTPUT_DIR / f"{output_ID}_thermal_conductivity.png",
        show_plot=show_plots,
        **wood_overrides,
    )

    contact_angle_df = regTPP_contact_angle(
        viscosity_df=viscosity_df,
        sample=sample,
        T_quench_C=T_quench_C,
        # Save the CSV once below, with the buffer and optional suffix.
        # Passing OUTPUT_DIR here would also create {sample}_contact_angle.csv.
        output_folder=None,
        make_plot=True,
        plot_path=OUTPUT_DIR / f"{output_ID}_contact_angle.png",
        show_plot=show_plots,
    )

    # Two-page A4 summary containing the principal RegTPP outputs.
    # The plotting function adds _page1 and _page2 before the file extension.
    RegTPP_plot_summary(
        phase_df=phase_simple_df,
        density_df=density_df,
        viscosity_df=viscosity_df,
        thermal_df=thermal_df,
        heat_capacity_df=heat_capacity_df,
        enthalpy_df=enthalpy_df,
        contact_angle_df=contact_angle_df,
        title=f" {run_ID} {sample} {buffer}",
        save_path=OUTPUT_DIR / f"{output_ID}_summary_A4.png",
        show=show_plots,
    )



    # Save outputs
    # ------------

    phase_df.to_csv(
        OUTPUT_DIR / f"{output_ID}_phase.csv",
        index=False,
    )

    phase_simple_df.to_csv(
        OUTPUT_DIR / f"{output_ID}_phase_simple.csv",
        index=False,
    )

    endmember_phase_df.to_csv(
        OUTPUT_DIR / f"{output_ID}_endmember_phase.csv",
        index=False,
    )

    viscosity_df.to_csv(
        OUTPUT_DIR / f"{output_ID}_viscosity.csv",
        index=False,
    )

    density_df.to_csv(
        OUTPUT_DIR / f"{output_ID}_density.csv",
        index=False,
    )


    heat_capacity_df.to_csv(
        OUTPUT_DIR / f"{output_ID}_Cp_sensible.csv",
        index=False,
    )

    enthalpy_df.to_csv(
        OUTPUT_DIR / f"{output_ID}_enthalpy.csv",
        index=False,
    )

    thermal_df.to_csv(
        OUTPUT_DIR / f"{output_ID}_thermal.csv",
        index=False,
    )

    contact_angle_df.to_csv(
        OUTPUT_DIR / f"{output_ID}_contact_angle.csv",
        index=False,
    )

    print("\nDensity-to-full-density test")
    print("----------------------------")
    print(f"sample                 = {sample}")
    print(f"buffer                 = {buffer}")
    print(f"output_ID              = {output_ID}")
    print(f"rho_bulk_RT_g_cm3      = {rho_bulk_RT_g_cm3:.4f}")
    print(f"rho_dense_RT_g_cm3     = {density_df['rho_dense_solid_g_cm3'].iloc[0]:.4f}")
    print(f"rho_rel0_RT            = {density_df['rho_rel0_RT'].iloc[0]:.4f}")
    print(f"T_onset_C              = {density_df['T_onset'].iloc[0]:.1f}")
    print(f"T_full_C               = {density_df['T_full'].iloc[0]:.1f}")
    print(f"densification_P        = {density_df['P'].iloc[0]:.3f}")
    print(f"eta_full_logPas        = {density_df['eta_full_logPas'].iloc[0]:.3f}")
    print(f"liquid_onset_min       = {density_df['liquid_onset_min'].iloc[0]:.6g}")
    print(f"liquid_viscosity_model = {viscosity_df['visc_model'].iloc[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="run_ID in run_parameters.xlsx")
    parser.add_argument("--skip-melts", action="store_true", help="Use existing alphaMELTS output")
    parser.add_argument("--show-plots", action="store_true", help="Open plot windows")
    args = parser.parse_args()
    run(args.run_id, skip_melts=args.skip_melts, show_plots=args.show_plots)
