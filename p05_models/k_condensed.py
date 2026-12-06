"""Condensed-phase conductivity: glass/minerals, then liquid-continuous mixing.

Fractions exclude pore space. Liquid is assumed interconnected whenever present.
The Maxwell-Eucken spherical-inclusion expression is used at all melt fractions;
its high-solid-fraction use is an effective-medium approximation.
"""
import numpy as np


def maxwell_eucken_liquid_continuous(k_solid, k_liquid, phi_liquid):
    """Return W/mK for solid inclusions in a continuous liquid matrix."""
    ks, kl, phi = np.broadcast_arrays(
        np.asarray(k_solid, dtype=float),
        np.asarray(k_liquid, dtype=float),
        np.asarray(phi_liquid, dtype=float),
    )
    if not (np.all(np.isfinite(ks)) and np.all(ks > 0)
            and np.all(np.isfinite(kl)) and np.all(kl > 0)):
        raise ValueError("Conductivities must be finite and positive.")
    if not np.all(np.isfinite(phi) & (phi >= 0) & (phi <= 1)):
        raise ValueError("Liquid volume fraction must be finite and in [0, 1].")
    solid_fraction = 1.0 - phi
    out = kl * (ks + 2 * kl + 2 * solid_fraction * (ks - kl)) / (
        ks + 2 * kl - solid_fraction * (ks - kl))
    # Exact endpoints avoid roundoff and match the existing no-melt calculation.
    return np.where(phi == 0, ks, np.where(phi == 1, kl, out))


def condensed_conductivity(k_mineral, k_glass, k_liquid,
                           mass_mineral, mass_glass, mass_liquid,
                           rho_mineral, rho_glass, rho_liquid):
    """Convert phase masses to volumes, mix glass/minerals, then include melt.

    Mass units may be arbitrary but must be consistent; densities use a common
    unit. The mineral conductivity describes the mineral-only mixture.
    """
    km, kg, kl, mm, mg, ml, rm, rg, rl = np.broadcast_arrays(*[
        np.asarray(x, dtype=float) for x in
        (k_mineral, k_glass, k_liquid, mass_mineral, mass_glass, mass_liquid,
         rho_mineral, rho_glass, rho_liquid)])
    for mass in (mm, mg, ml):
        if not np.all(np.isfinite(mass) & (mass >= 0)):
            raise ValueError("Phase masses must be finite and nonnegative.")
    for density in (rm, rg, rl):
        if not np.all(np.isfinite(density) & (density > 0)):
            raise ValueError("Phase densities must be finite and positive.")
    for k in (km, kg, kl):
        if not np.all(np.isfinite(k) & (k > 0)):
            raise ValueError("Phase conductivities must be finite and positive.")
    vm, vg, vl = mm / rm, mg / rg, ml / rl
    total = vm + vg + vl
    if np.any(total <= 0):
        raise ValueError("Total condensed-phase volume must be positive.")
    solid_volume = vm + vg
    phi_glass_solid = np.divide(vg, solid_volume,
        out=np.zeros_like(total), where=solid_volume > 0)
    ks = kg ** phi_glass_solid * km ** (1 - phi_glass_solid)
    phi_liquid = vl / total
    return {
        "k_condensed_WmK": maxwell_eucken_liquid_continuous(ks, kl, phi_liquid),
        "k_solid_intrinsic_WmK": ks,
        "k_liquid_WmK": kl,
        "phi_mineral_condensed": vm / total,
        "phi_glass_condensed": vg / total,
        "phi_liquid_condensed": phi_liquid,
    }
