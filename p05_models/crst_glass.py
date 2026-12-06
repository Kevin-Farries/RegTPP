# -*- coding: utf-8 -*-
"""
Glass crystallisation model for RegTPP.

This module deliberately keeps the glass crystallisation model separate from
RegTPP_main.py so the current empirical bridge can later be replaced by a more
physically based model.

Current approach
----------------
1. Estimate the empirical centre temperature, T_c, by linearly interpolating
   between a mare and highland value based on Al2O3 in the glass composition.
2. Convert temperature to a crystallised fraction with an S-shaped Matusita-
   type relation. For a fixed heating rate, the Matusita equation can be
   written in the form:

       ln[-ln(1 - x)] = A_30 - B / T - n_eff * ln(beta / 30)

   where x is the fraction crystallised, T is absolute temperature, and beta
   is a constant positive heating rate in degC/min. At 30 degC/min the previous
   formulation is recovered, with x(T_c) = 0.5 before the completion cutoff.
3. Set x to exactly 1 once the calculated fraction reaches GLASS_x_HIGH.

T_c remains an empirical midpoint, approximately representing the measured DSC
peak. It is not constrained to be the actual maximum of dx/dT. DT_c retains
its previous meaning: an approximate full transformation width, not T_c-T_x.
All empirical parameters are prescribed in model_settings. No experimental
fitting or data reads are performed here.
"""

import numpy as np
import pandas as pd

from p01_config.model_settings import (
    T_c_MARE,
    T_c_HIGH,
    AL2O3_MARE,
    AL2O3_HIGH,
    DT_c,
    GLASS_x_LOW,
    GLASS_x_HIGH,
    GLASS_N_EFF,
    GLASS_HEATING_RATE_C_MIN,
)

REFERENCE_HEATING_RATE_C_MIN = 30.0


def estimate_T_c_from_Al2O3(
    glass_ox_wt_pct: dict[str, float],
    T_c_mare_C: float = T_c_MARE,
    T_c_high_C: float = T_c_HIGH,
    Al2O3_mare_wt: float = AL2O3_MARE,
    Al2O3_high_wt: float = AL2O3_HIGH,
    clip: bool = True,
) -> float:
    """
    Estimate the empirical glass midpoint temperature from Al2O3 content.

    Inputs are wt% oxide values. Al2O3 is used as a mare/highland composition
    marker, not because Al2O3 alone controls crystallisation.
    """

    if "Al2O3" not in glass_ox_wt_pct:
        raise KeyError("glass_ox_wt_pct must contain an 'Al2O3' entry.")

    al = float(glass_ox_wt_pct["Al2O3"])

    if Al2O3_high_wt == Al2O3_mare_wt:
        raise ValueError("Al2O3_high_wt and Al2O3_mare_wt must be different.")

    f_high = (al - Al2O3_mare_wt) / (Al2O3_high_wt - Al2O3_mare_wt)

    if clip:
        f_high = min(max(f_high, 0.0), 1.0)

    return float(T_c_mare_C + f_high * (T_c_high_C - T_c_mare_C))


def matusita_crystallised_fraction(
    T_C,
    T_c_C: float,
    dT_cryst_C: float = DT_c,
    x_low: float = GLASS_x_LOW,
    x_high: float = GLASS_x_HIGH,
    heating_rate_C_min: float = GLASS_HEATING_RATE_C_MIN,
    n_eff: float | None = GLASS_N_EFF,
):
    """
    Return crystallised fraction x(T) using a Matusita-type S-curve.

    T_c_C is the midpoint at 30 degC/min, so x(T_c_C, 30) = 0.5.
    dT_cryst_C controls the approximate temperature interval over which the
    curve passes from x_low to x_high, using the previous width calculation.
    The endpoints are approximate because the midpoint is separately anchored.
    x_high also defines the hard completion cutoff: x >= x_high returns 1.

    Rate dependence is an additive offset in the transformed variable,
    -n_eff * ln(beta/30), not an additive temperature shift. GLASS_N_EFF may
    remain None for reference-rate predictions. Other rates require a separately
    fitted coefficient. Setting n_eff=0 explicitly disables the rate correction.

    The returned type follows the input type:
        scalar input -> float
        pandas Series input -> pandas Series with same index
        array-like input -> numpy ndarray
    """

    if not np.isfinite(dT_cryst_C) or dT_cryst_C <= 0:
        raise ValueError("dT_cryst_C must be greater than zero.")
    if not (0.0 < x_low < 0.5 < x_high < 1.0):
        raise ValueError("Require 0 < x_low < 0.5 < x_high < 1.")

    beta = float(heating_rate_C_min)
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("heating_rate_C_min must be finite and greater than zero.")
    if n_eff is None:
        if beta != REFERENCE_HEATING_RATE_C_MIN:
            raise ValueError(
                "Set GLASS_N_EFF to the separately fitted coefficient before "
                "predicting at rates other than 30 degC/min."
            )
        rate_offset = 0.0
    else:
        if not np.isfinite(n_eff) or n_eff < 0:
            raise ValueError("n_eff must be finite and non-negative, or None.")
        rate_offset = -float(n_eff) * np.log(beta / REFERENCE_HEATING_RATE_C_MIN)

    is_series = isinstance(T_C, pd.Series)
    index = T_C.index if is_series else None
    arr_C = np.asarray(T_C, dtype=float)

    T_mid_K = float(T_c_C) + 273.15
    T_low_K = float(T_c_C) - 0.5 * float(dT_cryst_C) + 273.15
    T_high_K = float(T_c_C) + 0.5 * float(dT_cryst_C) + 273.15

    if not np.isfinite(T_mid_K) or T_low_K <= 0:
        raise ValueError("Lowest crystallisation temperature must be above 0 K.")

    y_low = np.log(-np.log(1.0 - x_low))
    y_high = np.log(-np.log(1.0 - x_high))

    # Use the requested width to set the steepness. For heating, y increases
    # with T, so B is positive in y = A - B/T.
    B = (y_high - y_low) / ((1.0 / T_low_K) - (1.0 / T_high_K))

    # Set A so that x(T_c) = 0.5.
    y_mid = np.log(np.log(2.0))
    A = y_mid + B / T_mid_K

    T_K = arr_C + 273.15
    if np.any(T_K <= 0):
        raise ValueError("Temperatures must be above 0 K.")
    y = A - B / T_K + rate_offset
    x = -np.expm1(-np.exp(np.clip(y, -745.0, 700.0)))
    x = np.where(x >= x_high, 1.0, x)

    if np.isscalar(T_C):
        return float(x)
    if is_series:
        return pd.Series(x, index=index, name="glass_cryst_frac")
    return x


def glass_remaining_fraction(
    T_C,
    T_c_C: float,
    dT_cryst_C: float = DT_c,
    heating_rate_C_min: float = GLASS_HEATING_RATE_C_MIN,
    n_eff: float | None = GLASS_N_EFF,
):
    """
    Return the uncrystallised glass fraction remaining, equal to 1 - x(T).
    """

    x = matusita_crystallised_fraction(
        T_C=T_C,
        T_c_C=T_c_C,
        dT_cryst_C=dT_cryst_C,
        heating_rate_C_min=heating_rate_C_min,
        n_eff=n_eff,
    )
    return 1.0 - x


def get_glass_crystallisation_params(
    glass_ox_wt_pct: dict[str, float],
    dT_cryst_C: float = DT_c,
) -> dict[str, float]:
    """
    Convenience wrapper used by RegTPP_main.py.
    """

    T_c_C = estimate_T_c_from_Al2O3(glass_ox_wt_pct)

    return {
        "T_cryst_C": T_c_C,
        "dT_cryst_C": float(dT_cryst_C),
        "Al2O3_wt_pct": float(glass_ox_wt_pct["Al2O3"]),
    }


if __name__ == "__main__":
    T = np.linspace(650, 950, 301)
    params = get_glass_crystallisation_params({"Al2O3": 16.7})
    x = matusita_crystallised_fraction(T, params["T_cryst_C"])
    print(params)
    print(x[0], x[len(x)//2], x[-1])
