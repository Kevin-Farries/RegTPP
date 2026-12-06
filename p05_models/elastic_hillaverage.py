# -*- coding: utf-8 -*-
"""
Calculates hill average E and nu from sample dataframe of elastic properties

Inputs
------
    DataFrame: sample_props - data frame which must include K and G for each 
                                glass or mineral endmember
    DataFrame: sample_volpct - bulk majm composition by volume percent (can
                                include glass)
    
Output
------
    tuple: E, nu 


"""
import pandas as pd
import numpy as np


def elastic_hillaverage(sample_eprops_df: pd.DataFrame, vol_pct: dict) -> tuple:
    # Elastic properties
    K_i = sample_eprops_df["K"].to_numpy(dtype=float)
    G_i = sample_eprops_df["G"].to_numpy(dtype=float)

    # Convert volume percent to fraction (sum = 1)
    phi_i = pd.Series(vol_pct, dtype=float) / 100.0
    phi_i = phi_i.reindex(sample_eprops_df.index)
    phi_arr = phi_i.to_numpy(dtype=float)

    # Voigt bounds
    K_V = np.sum(phi_arr * K_i)
    G_V = np.sum(phi_arr * G_i)

    # Reuss bounds
    K_R = 1.0 / np.sum(phi_arr / K_i)
    G_R = 1.0 / np.sum(phi_arr / G_i)

    # Hill averages
    K_H = 0.5 * (K_V + K_R)
    G_H = 0.5 * (G_V + G_R)

    # Convert to E and nu
    E = 9.0 * K_H * G_H / (3.0 * K_H + G_H)
    nu = (3.0 * K_H - 2.0 * G_H) / (2.0 * (3.0 * K_H + G_H))

    return E, nu, K_H, G_H