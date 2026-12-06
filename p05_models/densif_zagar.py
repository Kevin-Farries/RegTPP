# -*- coding: utf-8 -*-
"""
Zagar-style viscous densification model.

Predicts relative density as a function of temperature using:
    - initial relative density
    - particle size
    - surface tension
    - heating rate
    - viscosity(T)

Densification begins automatically when viscosity first falls to or below
ETA_SINT_ONSET_PA_S.

Modified from the original exponential form by adding a density-dependent
slowing term:

    drho/dT = (gamma / (D * k * eta)) * (1 - rho)^m

where m = 1 gives behaviour closest to the original Zagar-style model, and
m > 1 progressively slows densification as density increases.
"""

# Libraries
# ---------
import numpy as np
import pandas as pd

# Imports
# -------
from p01_config.constants import (
    Gamma_liq,
    eta_Tg_logPas,
)

GAMMA_ZAGAR_N_M = Gamma_liq
ETA_SINT_ONSET_PA_S = 10 ** eta_Tg_logPas


# Orchestrator
# ------------

def zagar_rho_rel(
    eta_T_logPas: pd.Series,
    rho_rel0: float,
    D_um: float,
    k_K_min: float,
    m: float = 1.0,
) -> pd.Series:
    """
    Predict relative density as a function of temperature.

    Inputs
    ------
    eta_T_logPas : pd.Series
        Dynamic viscosity indexed by temperature in degC.
        Values in log(Pa.s).

    rho_rel0 : float
        Initial relative density, dimensionless.

    D_um : float
        Characteristic particle diameter in microns.

    k_K_min : float
        Heating rate in K/min.

    m : float, default 2.0
        Density-dependent slowing exponent.
        m = 1 gives behaviour closest to the original Zagar-style model.
        m > 1 slows densification more strongly as relative density increases.

    Output
    ------
    pd.Series
        Relative density indexed by temperature in degC.
    """
    if rho_rel0 <= 0 or rho_rel0 > 1:
        raise ValueError("rho_rel0 must be in the range 0 < rho_rel0 <= 1.")
    if D_um <= 0:
        raise ValueError("D_um must be > 0.")
    if k_K_min <= 0:
        raise ValueError("k_K_min must be > 0.")
    if m <= 0:
        raise ValueError("m must be > 0.")

    eta_T = 10 ** eta_T_logPas
    eta_T = _prepare_series(eta_T, "eta_T")

    T_all = eta_T.index.to_numpy(dtype=float)
    eta_all = eta_T.to_numpy(dtype=float)

    # Initialise output as constant initial relative density
    rho_rel = pd.Series(rho_rel0, index=eta_T.index, dtype=float, name="rho_rel")

    # Start densification when viscosity falls below threshold
    mask_sint = eta_all <= ETA_SINT_ONSET_PA_S

    # If onset is never reached, return constant relative density
    if not np.any(mask_sint):
        return rho_rel

    T_hot = T_all[mask_sint]
    eta_hot = eta_all[mask_sint]

    # Convert units
    D_m = D_um * 1e-6
    k_K_s = k_K_min / 60.0

    # Zagar prefactor
    pref = GAMMA_ZAGAR_N_M / (D_m * k_K_s)

    # Numerical integration of density-dependent densification rate
    rho_rel_hot = np.full_like(T_hot, rho_rel0, dtype=float)

    for i in range(1, len(T_hot)):
        dT = T_hot[i] - T_hot[i - 1]
    
        eta_mid = 0.5 * (eta_hot[i] + eta_hot[i - 1])
        rho_prev = rho_rel_hot[i - 1]
    
        if rho_prev >= 1.0:
            rho_rel_hot[i:] = 1.0
            break
    
        porosity_prev = max(1.0 - rho_prev, 0.0)
    
        drho_dT = pref / eta_mid * porosity_prev ** m
    
        rho_new = rho_prev + drho_dT * dT
    
        rho_rel_hot[i] = min(max(rho_new, rho_rel0), 1.0)

    # Numerical safety
    rho_rel_hot = np.clip(rho_rel_hot, rho_rel0, 1.0)

    # Write back to output series
    rho_rel.loc[T_hot] = rho_rel_hot
    rho_rel.name = "rho_rel"

    return rho_rel


# Helper
# ------

def _prepare_series(s: pd.Series, name: str) -> pd.Series:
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
    if s.index.has_duplicates:
        raise ValueError(f"{name} contains duplicate temperature indices.")
    if (s <= 0).any():
        raise ValueError(f"{name} contains non-positive values.")

    return s


# Test / example
# --------------

if __name__ == "__main__":

    import matplotlib.pyplot as plt

    T_C = np.linspace(20, 1400, 101)

    # Dummy viscosity curve in log(Pa.s)
    eta_vals = np.interp(
        T_C,
        [20, 700, 850, 950, 1100, 1400],
        [13, 12.5, 12, 9, 5, 1],
    )

    eta_T_logPas = pd.Series(eta_vals, index=T_C)

    fig, ax = plt.subplots()

    for m in [1.0, 1.5, 2.0, 2.5, 3.0]:
        rho_rel_T = zagar_rho_rel(
            eta_T_logPas=eta_T_logPas,
            rho_rel0=0.58,
            D_um=50,
            k_K_min=10,
            m=m,
        )

        ax.plot(T_C, rho_rel_T, label=f"m = {m}")

    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Relative density")
    ax.set_xlim(left=900)
    ax.set_ylim(0.55, 1.02)
    ax.grid(True)
    ax.legend()

    plt.show()