# -*- coding: utf-8 -*-
"""
Settings controlling the various models

"""

#Gamma_s
T_LOW = 25 # Lower bound of transition to high surface energy
T_HIGH = 400 # Upper bound of transition to high surface energy
EARTH_ATMOS = False # Default assumption that scenario is in vacuum

# Wood caclulation of granular regolith thermal conductivity

USE_D50 = True             # else use D25

"""
Following two lines are used to set the method of calculating the co-ordination
number for Wood.  
Set USE_WOOD_NONSPH_NC and USE_HALLER_NC to false to use Yang's co-ordination
number unmodified.
Set USE_WOOD_NONSPH_NC = True and USE_HALLER_NC = False to apply Woods limits
to the Yang formulation.  
Set USE_HALLER_NC = True to by-pass the Wood method of determining co-ordination
number and use Haller's formulation.  In this case the value of USE_WOOD_NONSPH_NC
is bypassed.
"""
USE_WOOD_NONSPH_NC = True   
USE_HALLER_NC = True
USE_SINTERING = True
FPORE = 0.46
Y_sc = 0.09
K_MELT_WMK = 1.5

# Kreiger-Dougherty model 
KRIEG_PHI_0 = 0.6
KRIEG_BPHI0 = 2.0

# Zagar densification
M = 3   # exponent to reduce desification rate at high temperatures not
        # used in current formulation with empirical J-curve densificaiton

#Glass crystallisation (all in degC)
T_c_MARE = 899          # Peak crystallisation for mare composition
T_c_HIGH = 990          # Peak crystallisation for Stillwater composition
DT_c = 83               # Range over which crystallisation occurs
GLASS_HEATING_RATE_C_MIN = 30.0     # Default prediction heating rate
GLASS_N_EFF = 2.4       # Set after separate BSB calibration
AL2O3_MARE = 16         # Al2O3 mass% of JSC-1A (used as mare comp.) 
AL2O3_HIGH = 33.71      # Al2O3 mass% of AnSt
GLASS_x_LOW = 0.01      # Mathematical requirement for onset
GLASS_x_HIGH = 0.99     # Mathematical requirement for completion.C:/Users/k_far/Downloads/RegTPP_glass_crystallisation_update/regtpp_glass_cryst_update/p06_workflows/RegTPP_main.py 

# Liquid-viscosity model
# ----------------------
DEFAULT_LIQUID_VISC_MODEL = "sehlke"

# Predictive contact-angle model
# ------------------------------
# Global parameters fitted in p04_preprocessing/Contact_angle_predictive.py
# using Sehlke suspension viscosity. The model is:
#
# theta = 90 degrees                                      for T < T90
# theta = theta_inf + (90 - theta_inf) exp[-b(T - T90)]  for T >= T90
#
# T90 is the heating-path temperature at which the suspension viscosity
# reaches CONTACT_ANGLE_LOG10_ETA90_LOGPAS.

CONTACT_ANGLE_VISCOSITY_COLUMN = "eta_sus_logPas"
CONTACT_ANGLE_LOG10_ETA90_LOGPAS = 3.5427
CONTACT_ANGLE_B_PER_C = 0.01484179
CONTACT_ANGLE_THETA_INF_DEG = 16.741953

# Densif_empirical
# ----------------
# Calibrated using Sehlke for JSC-2A, EAC-1 and TUBS-Sch.
J_POWER_P = 3.5
ETA_FULL_LOGPAS = 2.7
LIQUID_ONSET_MIN = 0.0
