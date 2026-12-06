# -*- coding: utf-8 -*-
"""Predict contact angle from a RegTPP viscosity-temperature path.

The global model fitted by p04_preprocessing/Contact_angle_predictive.py is

    theta(T) = theta_inf + (90 - theta_inf) exp[-b (T - T90)]

for T >= T90. Contact angle is held at 90 degrees for T < T90. T90 is the
heating-path temperature at which the selected log10 viscosity reaches the
fixed global viscosity criterion.

During slow cooling the predictive curve is retraced as a function of
temperature. If T_quench_C is specified, the cooling contact angle follows the
curve down to T_quench_C and is then held at theta(T_quench_C).
"""

from __future__ import annotations

from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def temperature_at_log_viscosity(
    target_log_viscosity: float,
    temperature_C,
    log_viscosity,
) -> float:
    """Interpolate temperature at a target log10 viscosity."""
    temperature_C = np.asarray(temperature_C, dtype=float)
    log_viscosity = np.asarray(log_viscosity, dtype=float)

    valid = np.isfinite(temperature_C) & np.isfinite(log_viscosity)
    temperature_C = temperature_C[valid]
    log_viscosity = log_viscosity[valid]
    if temperature_C.size < 2:
        raise ValueError("At least two finite temperature/viscosity points are required.")

    order = np.argsort(log_viscosity)
    x = log_viscosity[order]
    y = temperature_C[order]

    unique_x, inverse = np.unique(x, return_inverse=True)
    unique_y = np.array([y[inverse == i].mean() for i in range(len(unique_x))])

    if not (unique_x[0] <= target_log_viscosity <= unique_x[-1]):
        raise ValueError(
            f"Target log10 viscosity {target_log_viscosity:.4f} is outside "
            f"[{unique_x[0]:.4f}, {unique_x[-1]:.4f}]."
        )

    return float(np.interp(target_log_viscosity, unique_x, unique_y))


def predicted_contact_angle(
    temperature_C,
    T90_C: float,
    b_per_C: float,
    theta_inf_deg: float,
):
    """Evaluate the piecewise global predictive contact-angle model."""
    temperature_C = np.asarray(temperature_C, dtype=float)
    exponent = np.clip(
        -float(b_per_C) * (temperature_C - float(T90_C)),
        -700.0,
        700.0,
    )
    high_temperature_angle = (
        float(theta_inf_deg)
        + (90.0 - float(theta_inf_deg)) * np.exp(exponent)
    )
    return np.where(temperature_C < float(T90_C), 90.0, high_temperature_angle)


def contact_angle_from_viscosity_df(
    viscosity_df: pd.DataFrame,
    sample: str,
    log10_eta90_logPas: float,
    b_per_C: float,
    theta_inf_deg: float,
    T_col: str = "T_C",
    viscosity_col: str = "eta_sus_logPas",
    direction_col: str = "direction",
    T_quench_C: float | None = None,
) -> pd.DataFrame:
    """Predict contact angle with optional freezing below T_quench_C."""
    required = {T_col, viscosity_col}
    missing = required.difference(viscosity_df.columns)
    if missing:
        raise KeyError(
            "viscosity_df is missing required columns: "
            + ", ".join(sorted(missing))
        )

    df = viscosity_df.copy()
    if direction_col not in df.columns:
        df[direction_col] = "heating"

    df[T_col] = pd.to_numeric(df[T_col], errors="coerce")
    df[viscosity_col] = pd.to_numeric(df[viscosity_col], errors="coerce")

    direction = df[direction_col].astype(str).str.strip().str.casefold()
    heating = df.loc[
        direction.eq("heating"),
        [T_col, viscosity_col],
    ].dropna()
    heating = (
        heating.groupby(T_col, as_index=False)[viscosity_col]
        .mean()
        .sort_values(T_col)
    )

    if heating.empty:
        raise ValueError(
            f"No heating-path rows were found in {direction_col!r}."
        )

    T90_C = temperature_at_log_viscosity(
        target_log_viscosity=log10_eta90_logPas,
        temperature_C=heating[T_col],
        log_viscosity=heating[viscosity_col],
    )

    max_heating_temperature_C = float(heating[T_col].max())

    if T_quench_C is not None and not pd.isna(T_quench_C):
        T_quench_C = float(T_quench_C)
        if T_quench_C > max_heating_temperature_C:
            raise ValueError(
                f"T_quench_C ({T_quench_C:g} °C) exceeds the maximum heating "
                f"temperature ({max_heating_temperature_C:g} °C)."
            )
    else:
        T_quench_C = None

    out = df[[T_col, direction_col]].copy()
    out.insert(0, "Simulant", sample)

    out_direction = out[direction_col].astype(str).str.strip().str.casefold()
    heating_mask = out_direction.eq("heating")
    cooling_mask = out_direction.eq("cooling")

    out["contact_angle_deg"] = np.nan
    out.loc[heating_mask, "contact_angle_deg"] = predicted_contact_angle(
        temperature_C=out.loc[heating_mask, T_col],
        T90_C=T90_C,
        b_per_C=b_per_C,
        theta_inf_deg=theta_inf_deg,
    )
    cooling_temperature_C = out.loc[cooling_mask, T_col].to_numpy(dtype=float)
    cooling_evaluation_temperature_C = cooling_temperature_C.copy()

    if T_quench_C is not None:
        cooling_evaluation_temperature_C = np.maximum(
            cooling_evaluation_temperature_C,
            T_quench_C,
        )

    out.loc[cooling_mask, "contact_angle_deg"] = predicted_contact_angle(
        temperature_C=cooling_evaluation_temperature_C,
        T90_C=T90_C,
        b_per_C=b_per_C,
        theta_inf_deg=theta_inf_deg,
    )

    other_mask = ~(heating_mask | cooling_mask)
    if other_mask.any():
        out.loc[other_mask, "contact_angle_deg"] = predicted_contact_angle(
            temperature_C=out.loc[other_mask, T_col],
            T90_C=T90_C,
            b_per_C=b_per_C,
            theta_inf_deg=theta_inf_deg,
        )

    out["T90_C"] = T90_C
    out["max_heating_temperature_C"] = max_heating_temperature_C
    out["T_quench_C"] = T_quench_C
    out["is_contact_angle_frozen"] = False
    if T_quench_C is not None:
        out["is_contact_angle_frozen"] = (
            cooling_mask & (out[T_col] <= T_quench_C)
        )
    out["b_per_C"] = float(b_per_C)
    out["theta_inf_deg"] = float(theta_inf_deg)
    out["log10_eta90_logPas"] = float(log10_eta90_logPas)
    out["source_viscosity_col"] = viscosity_col
    return out


def plot_contact_angle_prediction_vs_measured(
    pred_df: pd.DataFrame,
    wet_df_long: pd.DataFrame | None = None,
    output_png: str | Path | None = None,
    show: bool = False,
):
    """Plot predicted contact-angle curves, optionally with measured data."""
    simulants = list(pred_df["Simulant"].dropna().unique())
    if not simulants:
        raise RuntimeError("Prediction dataframe is empty.")

    ncols = math.ceil(math.sqrt(len(simulants)))
    nrows = math.ceil(len(simulants) / ncols)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(4 * ncols, 4 * nrows),
        squeeze=False,
    )
    axes = axes.ravel()

    for i, simulant in enumerate(simulants):
        ax = axes[i]
        sim_prediction = pred_df[pred_df["Simulant"] == simulant]

        if "direction" in sim_prediction.columns:
            groups = sim_prediction.groupby("direction", sort=False)
        else:
            groups = [("prediction", sim_prediction)]

        for direction, curve in groups:
            curve = curve.sort_values("T_C")
            ax.plot(
                curve["T_C"],
                curve["contact_angle_pred_deg"],
                lw=2,
                label=str(direction).capitalize(),
            )

        if wet_df_long is not None and not wet_df_long.empty:
            measured = wet_df_long[wet_df_long["Simulant"] == simulant]
            for series, points in measured.groupby("Series", sort=False):
                ax.scatter(
                    points["T_C"],
                    points["contact_angle_deg"],
                    s=35,
                    facecolors="none",
                    edgecolors="black",
                    label=series,
                )

        ax.set_title(simulant)
        ax.set_xlabel("Temperature (°C)")
        ax.set_ylabel("Contact angle (°)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    for ax in axes[len(simulants):]:
        ax.axis("off")

    fig.tight_layout()
    if output_png is not None:
        fig.savefig(output_png, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
