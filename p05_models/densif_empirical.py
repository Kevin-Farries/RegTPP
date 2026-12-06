 # -*- coding: utf-8 -*-
"""
Empirical liquid-onset to suspension-viscosity densification model.

This model predicts relative density as a smooth empirical transition between:

    1. T_onset:
        first temperature where liquid_fraction > liquid_onset_min

    2. T_full:
        first temperature where suspension viscosity reaches:
            eta_sus_logPas <= eta_full_logPas

The transition is:

    x = (T - T_onset) / (T_full - T_onset)

    F = x ** P

    rho_rel = rho_rel0 + (1 - rho_rel0) * F

where x and F are clipped to [0, 1].

The exponent P controls the curve shape:
    P = 1       linear
    P > 1       J-shaped, slower initial densification
    P ~ 3-4     strongly delayed early densification

This model is empirical but physically anchored by:
    - onset of liquid formation
    - suspension-viscosity collapse threshold
"""

# Libraries
# ---------
import numpy as np
import pandas as pd
from p01_config.model_settings import (
    J_POWER_P,
    ETA_FULL_LOGPAS,
    LIQUID_ONSET_MIN,
    )


# Orchestrator
# ------------

def empirical_rho_rel(
    eta_sus_logPas: pd.Series,
    liquid_fraction: pd.Series,
    rho_rel0: float,
    P: float = J_POWER_P,
    eta_full_logPas: float = ETA_FULL_LOGPAS,
    liquid_onset_min: float = LIQUID_ONSET_MIN,
) -> pd.Series:
    """
    Predict relative density using an empirical liquid-onset to full-density
    transition.

    Inputs
    ------
    eta_sus_logPas : pd.Series
        Suspension viscosity indexed by temperature in degC.
        Values should be log10(Pa.s).

    liquid_fraction : pd.Series
        Liquid fraction indexed by temperature in degC.
        Values should be dimensionless, usually 0 to 1.

    rho_rel0 : float
        Initial relative density, dimensionless.

    P : float, default J_POWER_P
        Empirical J-curve exponent. The project default is defined in
        p01_config/model_settings.py.

    eta_full_logPas : float, default ETA_FULL_LOGPAS
        Suspension-viscosity threshold for full density, in log10(Pa.s).
        The project default is defined in p01_config/model_settings.py and was
        calibrated using Sehlke liquid viscosity.

    liquid_onset_min : float, default LIQUID_ONSET_MIN
        Liquid-fraction threshold for densification onset. The project default is
        defined in p01_config/model_settings.py.

    Output
    ------
    pd.Series
        Relative density indexed by temperature in degC.
    """

    out = empirical_densification_outputs(
        eta_sus_logPas=eta_sus_logPas,
        liquid_fraction=liquid_fraction,
        rho_rel0=rho_rel0,
        P=P,
        eta_full_logPas=eta_full_logPas,
        liquid_onset_min=liquid_onset_min,
    )

    return out["rho_rel"]


def empirical_densification_outputs(
    eta_sus_logPas: pd.Series,
    liquid_fraction: pd.Series,
    rho_rel0: float,
    P: float = J_POWER_P,
    eta_full_logPas: float = ETA_FULL_LOGPAS,
    liquid_onset_min: float = LIQUID_ONSET_MIN,
) -> pd.DataFrame:
    """
    Return full empirical densification diagnostic output.

    Inputs are the same as empirical_rho_rel().

    Output columns
    --------------
    rho_rel
        Predicted relative density.

    curve_x
        Normalised temperature progress between onset and full density.

    curve_F
        Empirical transition function, x ** P.

    liquid_fraction
        Input liquid fraction on the primary output grid. This grid defines
        densification onset.

    eta_sus_logPas
        Suspension viscosity interpolated onto the liquid-fraction grid. This
        is used to define the full-density endpoint after onset.

    T_onset
        Onset temperature, repeated as a column for convenience.

    T_full
        Full-density endpoint temperature, repeated as a column for convenience.
    """

    _validate_scalar_inputs(
        rho_rel0=rho_rel0,
        P=P,
        eta_full_logPas=eta_full_logPas,
        liquid_onset_min=liquid_onset_min,
    )

    # Prepare liquid fraction first and use its temperature grid as the
    # primary densification grid. This is important because densification
    # onset is defined by first liquid appearance, even if suspension
    # viscosity is still NaN or not physically meaningful at that temperature.
    liquid_fraction = _prepare_series(
        liquid_fraction,
        name="liquid_fraction",
        allow_non_positive=True,
    )

    eta_sus_logPas = _prepare_series(
        eta_sus_logPas,
        name="eta_sus_logPas",
        allow_non_positive=True,
    )

    # Use the full liquid-fraction grid as the output grid. The suspension
    # viscosity is interpolated onto this grid only after onset is identified.
    T_index = liquid_fraction.index
    eta_sus_logPas = _interp_to_index(eta_sus_logPas, T_index)

    T_onset = _first_temperature_where(
        liquid_fraction,
        liquid_fraction > liquid_onset_min,
    )

    T_full = _first_temperature_where_after(
        eta_sus_logPas,
        eta_sus_logPas <= eta_full_logPas,
        T_min=T_onset,
    )

    T = T_index.to_numpy(dtype=float)

    x = _calc_curve_x(T, T_onset, T_full)

    F = x ** P
    F = np.clip(F, 0.0, 1.0)

    rho_rel = rho_rel0 + (1.0 - rho_rel0) * F
    rho_rel = np.clip(rho_rel, rho_rel0, 1.0)

    out = pd.DataFrame(index=T_index)

    out["rho_rel"] = rho_rel
    out["curve_x"] = x
    out["curve_F"] = F
    out["liquid_fraction"] = liquid_fraction
    out["eta_sus_logPas"] = eta_sus_logPas
    out["T_onset"] = T_onset
    out["T_full"] = T_full
    out["P"] = float(P)
    out["eta_full_logPas"] = float(eta_full_logPas)
    out["liquid_onset_min"] = float(liquid_onset_min)

    return out


# Helpers
# -------

def _calc_curve_x(
    T: np.ndarray,
    T_onset: float,
    T_full: float,
) -> np.ndarray:
    """
    Calculate normalised transition coordinate x.
    """

    if not np.isfinite(T_onset) or not np.isfinite(T_full):
        return np.zeros_like(T, dtype=float)

    if T_full <= T_onset:
        return np.where(T < T_full, 0.0, 1.0)

    x = (T - T_onset) / (T_full - T_onset)
    x = np.clip(x, 0.0, 1.0)

    return x


def _first_temperature_where(
    s: pd.Series,
    condition: pd.Series,
) -> float:
    """
    Return the first temperature where condition is true.
    """

    condition = condition.reindex(s.index).fillna(False)

    if not condition.any():
        return np.nan

    return float(condition[condition].index[0])


def _first_temperature_where_after(
    s: pd.Series,
    condition: pd.Series,
    T_min: float,
) -> float:
    """
    Return the first temperature where condition is true at or after T_min.

    This is used for the full-density endpoint so that a low suspension
    viscosity value before liquid onset cannot define T_full. NaN values are
    ignored by the Boolean condition supplied by the caller.
    """

    condition = condition.reindex(s.index).fillna(False)

    if np.isfinite(T_min):
        condition = condition & (s.index.astype(float) >= float(T_min))

    if not condition.any():
        return np.nan

    return float(condition[condition].index[0])


def _interp_to_index(
    s: pd.Series,
    new_index: pd.Index,
) -> pd.Series:
    """
    Interpolate a temperature-indexed series onto another temperature grid.
    """

    s = _prepare_series(
        s,
        name=s.name if s.name is not None else "series",
        allow_non_positive=True,
    )

    new_index = pd.Index(new_index.astype(float), name="T_C")

    out = (
        s.reindex(s.index.union(new_index))
        .sort_index()
        .interpolate(method="index")
        .reindex(new_index)
    )

    out.name = s.name

    return out


def _prepare_series(
    s: pd.Series,
    name: str,
    allow_non_positive: bool = False,
) -> pd.Series:
    """
    Clean, sort, and validate a temperature-indexed series.
    """

    if not isinstance(s, pd.Series):
        raise TypeError(f"{name} must be a pandas Series.")

    s = s.copy().dropna()

    try:
        s.index = pd.Index(s.index.astype(float), name="T_C")
    except Exception as exc:
        raise TypeError(
            f"{name} index must be convertible to float temperature values."
        ) from exc

    s = s.sort_index()

    if s.empty:
        raise ValueError(f"{name} is empty after dropping NaN values.")

    # Collapse duplicate temperature rows conservatively.
    if s.index.has_duplicates:
        s = s.groupby(level=0).first()

    if not allow_non_positive and (s <= 0).any():
        raise ValueError(f"{name} contains non-positive values.")

    s.name = name

    return s


def _validate_scalar_inputs(
    rho_rel0: float,
    P: float,
    eta_full_logPas: float,
    liquid_onset_min: float,
) -> None:
    """
    Validate scalar model inputs.
    """

    if rho_rel0 <= 0 or rho_rel0 > 1:
        raise ValueError("rho_rel0 must be in the range 0 < rho_rel0 <= 1.")

    if P <= 0:
        raise ValueError("P must be > 0.")

    if not np.isfinite(eta_full_logPas):
        raise ValueError("eta_full_logPas must be finite.")

    if liquid_onset_min < 0:
        raise ValueError("liquid_onset_min must be >= 0.")


# Test / example
# --------------

if __name__ == "__main__":

    import matplotlib.pyplot as plt

    T_C = np.linspace(900, 1400, 501)

    liquid_fraction = np.interp(
        T_C,
        [900, 1050, 1150, 1250, 1400],
        [0.0, 0.0, 0.1, 0.5, 0.9],
    )

    eta_sus_logPas = np.interp(
        T_C,
        [900, 1050, 1150, 1250, 1400],
        [14.0, 12.0, 8.0, 2.0, 0.5],
    )

    liquid_fraction = pd.Series(liquid_fraction, index=T_C)
    eta_sus_logPas = pd.Series(eta_sus_logPas, index=T_C)

    fig, ax = plt.subplots()

    for P in [1.0, 2.0, 3.5, 5.0]:
        rho_rel = empirical_rho_rel(
            eta_sus_logPas=eta_sus_logPas,
            liquid_fraction=liquid_fraction,
            rho_rel0=0.58,
            P=P,
        )

        ax.plot(rho_rel.index, rho_rel, label=f"P = {P}")

    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Relative density")
    ax.set_ylim(0.55, 1.02)
    ax.grid(True)
    ax.legend()

    plt.show()
