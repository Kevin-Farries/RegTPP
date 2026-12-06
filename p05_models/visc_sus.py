# -*- coding: utf-8 -*-
"""
Suspension viscosity model using the Krieger-Dougherty formulation.

This module takes liquid viscosity in log10(Pa.s) and solid fraction phi,
then calculates suspension viscosity, also returned in log10(Pa.s).

Krieger-Dougherty formulation:

    eta_sus = eta_l * (1 - phi / phi_0) ** (-Bphi_0)

In log10 space:

    log10(eta_sus) = log10(eta_l) - Bphi_0 * log10(1 - phi / phi_0)

Inputs
------
l_visc : pd.Series
    Liquid viscosity in log10(Pa.s), indexed by temperature in degrees C.
phi : pd.Series
    Solid fraction, 0-1, indexed by temperature in degrees C.
phi_0 : float
    Maximum packing / infinite-viscosity solid fraction.
Bphi_0 : float
    Krieger-Dougherty exponent.

Output
------
sus_visc : pd.Series
    Suspension viscosity in log10(Pa.s), indexed by temperature in degrees C.

Notes
-----
The model is only evaluated where phi < phi_0. Where phi >= phi_0, the
suspension viscosity is treated as undefined and returned as NaN.
Values above 12 log10(Pa.s) are also returned as NaN.
"""

# Imports
# -------
import numpy as np
import pandas as pd

from p01_config.model_settings import KRIEG_PHI_0
from p01_config.model_settings import KRIEG_BPHI0


def get_sus_visc(
    l_visc: pd.Series,
    phi: pd.Series,
    phi_0: float = KRIEG_PHI_0,
    Bphi_0: float = KRIEG_BPHI0,
    max_log_visc: float = 12.0,
) -> pd.Series:
    """
    Calculate suspension viscosity from liquid viscosity and solid fraction.

    Parameters
    ----------
    l_visc : pd.Series
        Liquid viscosity in log10(Pa.s), indexed by temperature.
    phi : pd.Series
        Solid fraction, 0-1, indexed by temperature.
    phi_0 : float
        Solid fraction at infinite viscosity.
    Bphi_0 : float
        Krieger-Dougherty exponent.
    max_log_visc : float
        Upper cutoff in log10(Pa.s). Values above this are set to NaN.

    Returns
    -------
    pd.Series
        Suspension viscosity in log10(Pa.s), indexed like l_visc.
    """

    # Work on copies so the input series are not modified outside this function.
    l_visc = l_visc.copy()
    phi = phi.copy()

    # Make sure both indices are numeric temperature indices.
    l_visc.index = l_visc.index.astype(float)
    phi.index = phi.index.astype(float)

    # Sort to keep interpolation/alignment predictable.
    l_visc = l_visc.sort_index()
    phi = phi.sort_index()

    # If phi has duplicate temperature rows, combine them.
    # This is usually appropriate if duplicate rows represent solid-phase
    # contributions at the same temperature.
    phi = phi.groupby(level=0).sum()

    # Interpolate phi onto the liquid-viscosity temperature grid.
    phi = (
        phi.reindex(phi.index.union(l_visc.index))
        .interpolate(method="index")
        .reindex(l_visc.index)
    )

    # Start with empty output.
    sus_visc = pd.Series(index=l_visc.index, dtype=float, name=l_visc.name)

    # Valid only where phi is finite and less than phi_0.
    mask = phi.notna() & l_visc.notna() & (phi < phi_0)

    # Calculate log10 suspension viscosity.
    sus_visc.loc[mask] = l_visc.loc[mask] - Bphi_0 * np.log10(
        1.0 - phi.loc[mask] / phi_0
    )

    # Clean infinities and values above the cutoff.
    sus_visc = sus_visc.replace([np.inf, -np.inf], np.nan)
    sus_visc.loc[sus_visc > max_log_visc] = np.nan

    return sus_visc


if __name__ == "__main__":

    # Imports
    # -------
    from pathlib import Path
    import matplotlib.pyplot as plt

    # File paths
    # ----------
    HERE = Path(__file__).resolve().parents[1]

    aMelts_phi_path = (
        HERE / "p02_data" / "raw" / "aMelts" / "JSC-2A_NNO" / "output" / "Solid_comp_tbl.txt"
    )

    l_visc_path = (
        HERE / "p07_runs" / "260405_densific" / "output" / "l_visc_sehlke_wide.csv"
    )

    # Get liquid viscosity: log10(Pa.s)
    # -------------------------------
    l_visc_all_df = pd.read_csv(l_visc_path, index_col="T_C")
    l_visc_all_df.index = l_visc_all_df.index.astype(float)

    l_visc = l_visc_all_df["JSC-2A_20_50K"].sort_index()

    # Get solid fraction: 0-1
    # -----------------------
    solids_df = pd.read_csv(
        aMelts_phi_path,
        sep=r"\s+",
        skiprows=3,
        index_col="Temperature",
    )

    phi = solids_df["mass"] / 100.0
    phi.index = phi.index.astype(float)
    phi = phi.sort_index()

    # Calculate suspension viscosity.
    sus_visc = get_sus_visc(l_visc, phi)

    print("Liquid viscosity:")
    print(l_visc)
    print()
    print("Suspension viscosity:")
    print(sus_visc)

    # Plot
    # ----
    plt.plot(l_visc.index, l_visc.values, label="Liquid viscosity")
    plt.plot(sus_visc.index, sus_visc.values, label="Suspension viscosity")

    plt.xlabel("Temperature (°C)")
    plt.ylabel("log10 viscosity (Pa·s)")
    plt.legend()
    plt.grid(True)
    plt.show()
