# -*- coding: utf-8 -*-
"""
Wood model thermal conductivity vs temperature, driven by supplied density.
Condensed-phase conductivity is supplied separately as cond_prop_dict["k"].
Solid mechanical/contact properties remain in s_prop_dict.

This version deliberately does not run a densification model internally.
It expects the bulk-density history to have already been calculated upstream
(for example by RegTPP_main.regTPP_density_to_full_density()).

Optional sintering-growth extension
-----------------------------------
If use_sintering_growth=True, the supplied density history is also converted to
relative density and used with the German neck-growth relation:

    Rcon/Rs = 1.9 * sqrt(1 - (rho_rel0 / rho_rel_T) ** (1/3))

The effective contact radius is then:

    Rcon_eff = min(Rcrit, max(Rcon_eff_wood, Rcon_german))

So the density evolution still comes from the empirical densification workflow,
while Wood + German only converts that density/contact history into thermal
conductivity.

Inputs
------
s_prop_dict : dict
    Solid property dictionary, expected keys:
        "rho"      : pd.Series or array-like, g/cm3
        "k"        : pd.Series or array-like, W/m/K
        "Cp"       : pd.Series or array-like, J/g/K
        "E"        : scalar
        "nu"       : scalar
        "Gamma"    : pd.Series or array-like, J/m2
        "sigma_y"  : scalar

g_prop_dict : dict
    Gas property dictionary, expected keys:
        "gas_ID"
        "P_mbar"
        "k_g0"
        "gamma"
        "Pr_gamma_ratio"
        "d_gk"
        "alpha_th"
        "Theta_vib_K"
        "M_bar"

p_prop_dict : dict
    Particle property dictionary, expected keys:
        "Psi"
        "Omega"
        "D_25"   # micron
        "D_50"   # micron

T_C : array-like
    Temperatures in degC.

P_litho : float
    Lithostatic pressure, Pa.

rho_bulk : float or pd.Series or array-like
    Bulk density, g/cm3, already calculated upstream.

rho_dense_solid : float or pd.Series or array-like, optional
    Dense solid/system density, g/cm3. If omitted, s_prop_dict["rho"] is used.
    For RegTPP integration, pass density_df["rho_dense_solid_g_cm3"] here.

use_sintering_growth : bool
    If True, use the supplied rho_bulk/rho_dense_solid history to calculate
    German contact growth.

rho_rel0 : float, optional
    Initial relative density for the German relation. If omitted, the first
    value of rho_bulk / rho_dense_solid is used.

Outputs
-------
pd.DataFrame with columns including:
    T_C, phi, rho_rel, Nc,
    Rcrit_Rs, Rcon_eff_wood_Rs, Rcon_Rs_sint, Rcon_german_Rs, Rcon_eff_Rs,
    kg_WmK, kr_WmK, kgr_WmK, fsc, keff_WmK, alpha_mm2s
"""

# Libraries
# ---------
import numpy as np
import pandas as pd
import math

import p01_config.constants as cst
import p01_config.model_settings as ms
from p05_models.densif_sint_german import get_sint_Rcon_Rs

# USER SETTINGS
# -------------
USE_D50 = ms.USE_D50
FPORE = ms.FPORE
YSC = ms.Y_sc
USE_WOOD_NONSPH_NC = ms.USE_WOOD_NONSPH_NC
USE_HALLER_NC = ms.USE_HALLER_NC
EPSILON = cst.epsilon

# Unit assumptions for supplied dictionaries
E_INPUT_UNIT = "GPa"        # "Pa", "MPa", "GPa"
SIGY_INPUT_UNIT = "GPa"     # "Pa", "MPa", "GPa"

# Optional floors/limits for numerical stability
ALPHA_K_MIN = 1.000001
FSC_MAX = 1.0
FSC_MIN = 0.0
PHI_MIN = 1e-6
PHI_MAX = 0.95


# Constants
# ---------
kB = 1.380649e-23
NA = 6.02214076e23
SIGMA_SB = 5.670374419e-8
PI = np.pi


# Main orchestrator
# -----------------
def wood_keff_vs_T(
        s_prop_dict,
        g_prop_dict,
        cond_prop_dict,
        p_prop_dict,
        T_C,
        P_litho,
        rho_bulk,
        rho_dense_solid=None,
        use_sintering_growth=False,
        rho_rel0=None,
        *,
        f_pore=None,
        Y_sc=None,
        epsilon=None,
        Gamma_scale=1.0,
        ):
    """
    Calculate Wood effective thermal conductivity over a temperature path.

    The density path is supplied directly. No densification model is called
    inside this function.

    cond_prop_dict["k"] is the intrinsic mineral/glass/liquid conductivity
    (W/mK), excluding pores. It is used in the contact-conduction calculation
    and effective-medium bounds. s_prop_dict retains solid-only conductivity,
    density, heat capacity and mechanical/contact properties. Gas and radiation
    are handled separately here. The condensed dictionary is required explicitly.
    f_pore, Y_sc and epsilon use the configured defaults when omitted.
    Gamma_scale multiplies the calculated grain surface energy at every
    temperature, preserving its composition and atmosphere dependence.
    """

    f_pore = FPORE if f_pore is None else float(f_pore)
    Y_sc = YSC if Y_sc is None else float(Y_sc)
    epsilon = EPSILON if epsilon is None else float(epsilon)
    Gamma_scale = float(Gamma_scale)
    if not np.isfinite(f_pore) or f_pore <= 0:
        raise ValueError("f_pore must be finite and greater than zero.")
    if not np.isfinite(Y_sc) or Y_sc < 0:
        raise ValueError("Y_sc must be finite and non-negative.")
    if not np.isfinite(epsilon) or not 0 < epsilon <= 1:
        raise ValueError("epsilon must be finite and in (0, 1].")
    if not np.isfinite(Gamma_scale) or Gamma_scale < 0:
        raise ValueError("Gamma_scale must be finite and non-negative.")

    T_C = np.asarray(T_C, dtype=float)
    T_K = T_C + 273.15

    rho_solid_gcc = _to_numpy_series(s_prop_dict["rho"], T_C)
    ks_solid_arr = _to_numpy_series(s_prop_dict["k"], T_C)
    k_cond_arr = _to_numpy_series(cond_prop_dict["k"], T_C)
    if not np.all(np.isfinite(k_cond_arr) & (k_cond_arr > 0)):
        raise ValueError("cond_prop_dict[\"k\"] must be finite and positive.")
    Cp_arr = _to_numpy_series(s_prop_dict["Cp"], T_C)
    Gamma_arr = _to_numpy_series(s_prop_dict["Gamma"], T_C) * Gamma_scale
    rho_bulk_arr = _to_numpy_series(rho_bulk, T_C)

    if rho_dense_solid is None:
        rho_dense_arr = rho_solid_gcc.copy()
    else:
        rho_dense_arr = _to_numpy_series(rho_dense_solid, T_C)

    E_pa = _convert_E_to_Pa(s_prop_dict["E"])
    nu = float(s_prop_dict["nu"])
    sigma_y_pa = _convert_sigma_y_to_Pa(s_prop_dict["sigma_y"])

    Psi = float(p_prop_dict["Psi"])
    Omega = float(p_prop_dict["Omega"])
    ds = _mean_particle_diameter_m(p_prop_dict)
    Rs = ds / 2.0
    nsh = _calc_nsh(Psi)

    rho_rel_arr = rho_bulk_arr / rho_dense_arr
    if rho_rel0 is None:
        rho_rel0 = float(rho_rel_arr[0])
    else:
        rho_rel0 = float(rho_rel0)

    if not (0.0 < rho_rel0 <= 1.0):
        raise ValueError(
            f"Initial relative density is invalid: {rho_rel0:.4f}"
        )

    phi_arr = _calc_porosity(rho_bulk_arr, rho_dense_arr)

    # -------------------------
    # Optional sintering branch
    # -------------------------
    Rcon_Rs_arr = np.zeros(len(T_C), dtype=float)
    Rcon_german_arr = np.zeros(len(T_C), dtype=float)

    if use_sintering_growth:
        Rcon_Rs = get_sint_Rcon_Rs(
            rho_r_0=rho_rel0,
            rho_r_T=rho_rel_arr,
        )
        Rcon_Rs = np.asarray(Rcon_Rs, dtype=float)
        Rcon_Rs = np.nan_to_num(Rcon_Rs, nan=0.0, posinf=0.0, neginf=0.0)
        Rcon_Rs = np.clip(Rcon_Rs, 0.0, None)

        Rcon_Rs_arr = Rcon_Rs
        Rcon_german_arr = Rs * Rcon_Rs

    rows = []

    for i in range(len(T_C)):
        Tki = T_K[i]
        phi = float(phi_arr[i])
        k_condensed = float(k_cond_arr[i])
        Gamma = float(Gamma_arr[i])
        rho_bulk_i = float(rho_bulk_arr[i])
        rho_dense_i = float(rho_dense_arr[i])
        rho_rel_i = float(rho_rel_arr[i])
        Cp_i = float(Cp_arr[i])

        Nc = _calc_coordination_number(phi, Psi)
        Rcrit = _calc_Rcrit(Rs, Nc)
        dpore = _calc_dpore(ds, Psi, phi, fpore=f_pore)

        Fmech = (4.0 * PI * Rs**2 * float(P_litho)) / (Nc * (1.0 - phi))

        kr = _calc_kr(Tki, dpore, epsilon=epsilon)
        kg = _calc_kg(Tki, dpore, kr, g_prop_dict)
        kgr = kg + kr

        Rloc = _calc_Rloc(
            Rs=Rs,
            Psi=Psi,
            Omega=Omega,
            E_pa=E_pa,
            nu=nu,
            sigma_y_pa=sigma_y_pa,
            Gamma=Gamma,
            Fmech=Fmech,
        )

        Rcon_jkr = _calc_Rcon_jkr(
            Rloc=Rloc,
            E_pa=E_pa,
            nu=nu,
            Gamma=Gamma,
            Fmech=Fmech,
        )

        Rcon_pteq = _calc_Rcon_pteq_bob(
            Rloc=Rloc,
            ks=k_condensed,
            kgr=kgr,
        )

        Rcon_eff_wood = _calc_Rcon_eff(Rcon_jkr, Rcon_pteq)
        Rcon_german = Rcon_german_arr[i]

        Rcon_eff = _calc_Rcon_eff_sintering_limited(
            Rcon_eff_wood=Rcon_eff_wood,
            Rcon_german=Rcon_german,
            Rcrit=Rcrit,
        )

        fsc = _calc_fsc(
            Nc=Nc,
            Rcon_eff=Rcon_eff,
            Rcrit=Rcrit,
            Ysc=Y_sc,
            Zsc=1.0,
        )

        keff_min, keff_max = _calc_keff_bounds(
            ks=k_condensed,
            kgr=kgr,
            phi=phi,
            nsh=nsh,
        )

        keff = _calc_keff(keff_min, keff_max, fsc)

        alpha_mm2s = _calc_alpha_mm2s(
            k_WmK=keff,
            rho_gcc=rho_bulk_i,
            Cp_JgK=Cp_i,
        )

        rows.append({
            "T_C": T_C[i],
            "phi": phi,
            "rho_rel": rho_rel_i,
            "Nc": Nc,

            # Absolute lengths
            "Rs_m": Rs,
            "Rcrit_m": Rcrit,
            "dpore_m": dpore,
            "Rloc_m": Rloc,
            "Rcon_jkr_m": Rcon_jkr,
            "Rcon_pteq_m": Rcon_pteq,
            "Rcon_eff_wood_m": Rcon_eff_wood,
            "Rcon_german_m": Rcon_german,
            "Rcon_eff_m": Rcon_eff,

            # Dimensionless radii relative to particle radius
            "Rcrit_Rs": Rcrit / Rs if Rs > 0 else np.nan,
            "Rloc_Rs": Rloc / Rs if Rs > 0 else np.nan,
            "Rcon_jkr_Rs": Rcon_jkr / Rs if Rs > 0 else np.nan,
            "Rcon_pteq_Rs": Rcon_pteq / Rs if Rs > 0 else np.nan,
            "Rcon_eff_wood_Rs": Rcon_eff_wood / Rs if Rs > 0 else np.nan,
            "Rcon_Rs_sint": Rcon_Rs_arr[i],
            "Rcon_german_Rs": Rcon_german / Rs if Rs > 0 else np.nan,
            "Rcon_eff_Rs": Rcon_eff / Rs if Rs > 0 else np.nan,

            "kg_WmK": kg,
            "kr_WmK": kr,
            "kgr_WmK": kgr,
            "fsc": fsc,
            "keff_min_WmK": keff_min,
            "keff_max_WmK": keff_max,
            "keff_WmK": keff,
            "alpha_mm2s": alpha_mm2s,
            "rho_bulk_g_cm3": rho_bulk_i,
            "rho_dense_solid_g_cm3": rho_dense_i,
            "rho_solid_prop_g_cm3": rho_solid_gcc[i],
            "Cp_solid_JgK": Cp_i,
            "ks_WmK": ks_solid_arr[i],
            "k_condensed_WmK": k_condensed,
        })

    return pd.DataFrame(rows)


# Helper functions
# ----------------
def _to_numpy_series(values, T_C):
    """
    Return values as numpy array aligned to T_C length.
    If scalar, broadcasts.
    If Series, assumes same order as T_C.
    """
    if np.isscalar(values):
        return np.full(len(T_C), float(values), dtype=float)

    if isinstance(values, pd.Series):
        arr = values.to_numpy(dtype=float)
    else:
        arr = np.asarray(values, dtype=float)

    if len(arr) != len(T_C):
        raise ValueError("Array/Series length does not match T_C length.")

    return arr


def _convert_pressure_mbar_to_pa(P_mbar):
    return float(P_mbar) * 100.0


def _convert_E_to_Pa(E_val):
    if E_INPUT_UNIT == "Pa":
        return float(E_val)
    if E_INPUT_UNIT == "MPa":
        return float(E_val) * 1e6
    if E_INPUT_UNIT == "GPa":
        return float(E_val) * 1e9
    raise ValueError("Invalid E_INPUT_UNIT")


def _convert_sigma_y_to_Pa(sigy_val):
    if SIGY_INPUT_UNIT == "Pa":
        return float(sigy_val)
    if SIGY_INPUT_UNIT == "MPa":
        return float(sigy_val) * 1e6
    if SIGY_INPUT_UNIT == "GPa":
        return float(sigy_val) * 1e9
    raise ValueError("Invalid SIGY_INPUT_UNIT")


def _mean_particle_diameter_m(p_prop_dict):
    d_um = p_prop_dict["D_50"] if USE_D50 else p_prop_dict["D_25"]
    return float(d_um) * 1e-6


def _calc_porosity(rho_bulk_gcc_arr, rho_solid_gcc_arr):
    """
    Porosity from bulk and solid density.
    """
    phi = 1.0 - (rho_bulk_gcc_arr / rho_solid_gcc_arr)
    return np.clip(phi, PHI_MIN, PHI_MAX)


def _calc_alpha_mm2s(k_WmK, rho_gcc, Cp_JgK):
    """
    Thermal diffusivity in mm2/s.

    With:
        k    in W/m/K
        rho  in g/cm3
        Cp   in J/g/K

    alpha = k / (rho * Cp) gives mm2/s directly.
    """
    denom = rho_gcc * Cp_JgK
    if denom <= 0.0:
        return np.nan
    return k_WmK / denom


def _calc_nsh(Psi):
    return 3.0 / float(Psi)


def _calc_coordination_number(phi, Psi):
    """
    Yang et al. spherical relation, with Wood-style minimum for non-spherical
    OR Haller formula as reported by German.
    """
    phi = float(phi)

    if not USE_HALLER_NC:
        Nc_yang = 2.02 * (
            (1.0 + 87.38 * (1.0 - phi)**4) /
            (1.0 + 25.81 * (1.0 - phi)**4)
        )

        if not USE_WOOD_NONSPH_NC:
            return Nc_yang

        if Psi < 0.6:
            Nc_min = 6.0
        else:
            Nc_min = 10.5 - 7.5 * Psi

        return max(Nc_yang, Nc_min)

    Nc_haller = -8 * math.log(phi)
    return Nc_haller


def _calc_Rcrit(Rs, Nc):
    """
    Wood Eq. 21:
        Rcrit / Rs = 2*sqrt(Nc - 1) / Nc
    """
    if Nc <= 1.0 or Rs <= 0.0:
        return 0.0
    return Rs * (2.0 * np.sqrt(Nc - 1.0) / Nc)


def _calc_dpore(ds, Psi, phi, fpore=FPORE):
    return (2.0 * ds / 3.0) * (Psi * phi / (1.0 - phi)) * fpore


def _calc_vibrational_contribution(T_K, Theta_vib_K):
    """
    Eq. 11 style contribution.
    Accepts scalar or iterable Theta_vib_K.
    """
    if np.isscalar(Theta_vib_K):
        thetas = [float(Theta_vib_K)]
    else:
        thetas = [float(x) for x in Theta_vib_K]

    nvib_sum = 0.0
    for theta in thetas:
        x = theta / T_K
        ex = np.exp(x)
        nvib_sum += (x**2) * ex / (ex - 1.0)**2

    return nvib_sum


def _calc_kg0(T_K, g_prop_dict):
    """
    Gas conductivity in free space from kinetic theory.
    Uses Wood Eq. 9-11 style form.
    """
    M_bar = float(g_prop_dict["M_bar"])          # g/mol
    m_g = (M_bar / 1000.0) / NA                  # kg / molecule
    d_gk = float(g_prop_dict["d_gk"])            # m
    gas_ID = str(g_prop_dict["gas_ID"]).upper()

    if gas_ID in {"N2", "CO2", "O2", "CO"}:
        nrot = 2
    else:
        nrot = 3

    Theta_vib_K = g_prop_dict["Theta_vib_K"]

    Cv = kB * NA * (
        1.5 +
        0.5 * nrot +
        _calc_vibrational_contribution(T_K, Theta_vib_K)
    )  # J/mol/K

    kg0 = (
        (25.0 / 32.0) *
        np.sqrt((kB * T_K) / (PI * m_g)) *
        (Cv / (NA * d_gk**2))
    )

    return kg0


def _calc_mean_free_path(T_K, P_pa, M_bar_gmol, d_gk):
    """
    Standard kinetic-theory mean free path.
    """
    return kB * T_K / (np.sqrt(2.0) * PI * d_gk**2 * P_pa)


def _calc_kg(T_K, dpore, kr_guess, g_prop_dict):
    """
    Gas conductivity with Knudsen correction.
    Uses Eq. 7 structure.
    """
    P_pa = _convert_pressure_mbar_to_pa(g_prop_dict["P_mbar"])

    if P_pa <= 1e-6:
        return 0.0

    gamma = float(g_prop_dict["gamma"])
    Pr_gamma_ratio = float(g_prop_dict["Pr_gamma_ratio"])
    alpha_th = float(g_prop_dict["alpha_th"])
    M_bar = float(g_prop_dict["M_bar"])
    d_gk = float(g_prop_dict["d_gk"])

    kg0 = _calc_kg0(T_K, g_prop_dict)
    Pr = Pr_gamma_ratio * gamma

    lam = _calc_mean_free_path(T_K, P_pa, M_bar, d_gk)
    Kn = lam / dpore

    coeff = (
        2.0 *
        ((2.0 * gamma) / (gamma + 1.0)) *
        (1.0 / Pr) *
        ((2.0 - alpha_th) / alpha_th)
    )

    kg = kg0 / (1.0 + coeff * Kn)
    return kg


def _calc_kr(T_K, dpore, epsilon=EPSILON):
    return 4.0 * (epsilon / (2.0 - epsilon)) * dpore * SIGMA_SB * T_K**3


def _calc_Rloc(Rs, Psi, Omega, E_pa, nu, sigma_y_pa, Gamma, Fmech):
    """
    Wood Eq. 41 ingredients:
        max(Omega*Psi*Rs, Rloc_Y_Gamma, Rloc_Y_g)
    """
    K_nu = 1.271 + 1.148 * nu
    M0 = 0.455 if abs(nu - 0.25) < 0.04 else 0.432

    Rloc_Y_Gamma = (
        (18.0 * M0**3 / PI**2) *
        (Gamma * E_pa**2) /
        (sigma_y_pa**3 * (1.0 - nu**2)**2)
    )

    if Fmech <= 0.0:
        Rloc_Y_g = 0.0
    else:
        Rloc_Y_g = np.sqrt(
            (6.0 * Fmech * E_pa**2) /
            (PI**3 * K_nu**3 * sigma_y_pa**3 * (1.0 - nu**2)**2)
        )

    return max(Omega * Psi * Rs, Rloc_Y_Gamma, Rloc_Y_g)


def _calc_Rcon_jkr(Rloc, E_pa, nu, Gamma, Fmech):
    """
    Wood Eq. 42-43.
    """
    FJKR = (
        Fmech +
        3.0 * PI * Gamma * Rloc +
        np.sqrt(
            6.0 * PI * Gamma * Rloc * Fmech +
            (3.0 * PI * Gamma * Rloc)**2
        )
    )

    Rcon = (
        (3.0 * Rloc * (1.0 - nu**2) / (4.0 * E_pa)) *
        FJKR
    )**(1.0 / 3.0)

    return Rcon


def _calc_Rcon_pteq_bob(Rloc, ks, kgr):
    """
    Wood Eq. 35.
    """
    alpha_k = max(ks / max(kgr, 1e-30), ALPHA_K_MIN)
    return Rloc * (np.log(alpha_k) / alpha_k)


def _calc_Rcon_eff(Rcon_jkr, Rcon_pteq):
    """
    Wood Eq. 36.
    """
    denom = Rcon_pteq + Rcon_jkr
    if denom <= 0.0:
        return 0.0

    return (
        Rcon_pteq +
        Rcon_jkr -
        (Rcon_pteq * Rcon_jkr / denom)
    )


def _calc_Rcon_eff_sintering_limited(Rcon_eff_wood, Rcon_german, Rcrit):
    """
    Final effective contact radius:
        max(Wood, German), limited to Wood Rcrit.
    """
    return min(float(Rcrit), max(float(Rcon_eff_wood), float(Rcon_german)))


def _calc_fsc(Nc, Rcon_eff, Rcrit, Ysc=YSC, Zsc=1.0):
    """
    Wood Eq. 19 / 22.
    """
    if Nc <= 0.0 or Rcrit <= 0.0:
        return 0.0

    fsc = Ysc * Nc * (Rcon_eff / Rcrit)**Zsc
    return float(np.clip(fsc, FSC_MIN, FSC_MAX))


def _calc_keff_bounds(ks, kgr, phi, nsh):
    """
    Wood Eq. 4-5 with corrected denominator signs.
    """
    num_min = ((nsh - 1.0) * kgr + ks) - (nsh - 1.0) * (kgr - ks) * (1.0 - phi)
    den_min = ((nsh - 1.0) * kgr + ks) + (kgr - ks) * (1.0 - phi)
    keff_min = kgr * (num_min / den_min)

    num_max = ((nsh - 1.0) * ks + kgr) - (nsh - 1.0) * (ks - kgr) * phi
    den_max = ((nsh - 1.0) * ks + kgr) + (ks - kgr) * phi
    keff_max = ks * (num_max / den_max)

    return keff_min, keff_max


def _calc_keff(keff_min, keff_max, fsc):
    return keff_min + fsc * (keff_max - keff_min)



