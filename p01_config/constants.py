# -*- coding: utf-8 -*-
"""
Created on Mon Mar  9 10:40:31 2026

@author: k_far
"""

# Oxide molar masses
MOLAR_MASS_OX = {
    "SiO2": 60.0843,
    "TiO2": 79.866,
    "Al2O3": 101.9613,
    "Fe2O3": 159.688,
    "FeO": 71.844,
    "MgO": 40.3044,
    "CaO": 56.0774,
    "Na2O": 61.9789,
    "K2O": 94.196,
    "MnO": 70.9374,
    "Cr2O3": 151.9904,
    "P2O5": 141.9445,
    "SO3": 80.0632,
    "H2O": 18.01528,
    "NiO": 74.6928,
    "CoO": 74.9326,
}

# Factor to convert FeO to Fe2O3 equivalent
FE_FACTOR = 1.1113

# List of oxides (need to confirm if SO3 is needed)
OXIDES = [
    "SiO2","TiO2","Al2O3","Fe2O3","FeO",
    "MnO","MgO","CaO","Na2O","K2O","P2O5","Cr2O3", "SO3"
]

# Physical constants
SIGMA_SB = 5.670374419e-8 # Stephan Boltzman (W/m2/K4)
k_B = 1.380649e-23 # Boltzmann constant (J/K)
N_A = 6.02214076e23

# Air properties
RS_AIR = 287.05 #Specific gas constant J/kg/K
Pr_AIR = 0.71   #Prandlt number for air

# H/sigma_y ratio
H_sigma_ratio = 3

# Regolith emissivity
epsilon = 0.90

# Surface energies (J/m2)
Gamma_RT = 0.05
Gamma_HT_GL = 0.8

# Liquid surface tension
Gamma_liq = 0.4 #(N/m)

# Assumed viscosity for glass transition
eta_Tg_logPas = 12




