# -*- coding: utf-8 -*-
"""
Calculates Rcon/Rs based on German's formula of neck growth during sintering:

    Rcon/Rs = 1.9 * sqrt(1 - (rho_r_0/rho_r)^(1/3))

where:
    Rcon = contact radius
    Rs   = sphere radius
    
This is used to extend p05_models/k_reg_wood.py into the sintering region.

Inputs
------
rho_r_0 : float
    Initial relative density of green body.

rho_r_T : np.ndarray or pd.Series
    Relative density series from p05_models/densif_zagar.py

Output
------
np.ndarray
    Series of ratio Rcon/Rs.
"""

import pandas as pd
import numpy as np


def get_sint_Rcon_Rs(rho_r_0: float, rho_r_T: np.ndarray) -> np.ndarray:
    """
    German neck-growth relation expressed using Wood-style notation.

    Returns
    -------
    np.ndarray
        Rcon/Rs
    """
    Rcon_Rs = 1.9 * np.sqrt(1 - (rho_r_0 / rho_r_T) ** (1 / 3))
    return Rcon_Rs


# Test as main
# ------------
if __name__ == "__main__":

    from p05_models.densif_zagar import zagar_rho_rel
    import matplotlib.pyplot as plt

    T_C = np.linspace(20, 1400, 101)

    # Dummy viscosity curve
    eta_vals = 10 ** np.interp(
        T_C,
        [20, 700, 850, 950, 1100, 1400],
        [13, 12.5, 12, 9, 5, 1]
    )
    eta_T = pd.Series(eta_vals, index=T_C)

    rho_rel_T = zagar_rho_rel(
        eta_T=eta_T,
        rho_rel0=0.58,
        D_um=50,
        k_K_min=10,
    )

    Rcon_Rs = get_sint_Rcon_Rs(0.58, rho_rel_T)

    fig, axs = plt.subplots(2, 1, figsize=(5, 10))

    axs[0].plot(T_C, rho_rel_T)
    axs[0].set_ylabel("Relative density")

    axs[1].plot(T_C, Rcon_Rs)
    axs[1].set_ylabel(r"$R_{con}/R_s$")
    axs[1].set_xlabel("Temperature (°C)")

    plt.tight_layout()
    plt.show()

    print(Rcon_Rs)