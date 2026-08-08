"""
Common utilities for PDRC simulations — climate data, material properties,
and shared physics helpers for Pakistani cities.
"""
import numpy as np
import pandas as pd

SIGMA = 5.670374419e-8  # Stefan-Boltzmann constant, W/m²/K⁴
S0   = 1366             # Solar constant, W/m²

# Concrete / insulation
RCC_K     = 1.8    # W/mK
RCC_RHO   = 2400   # kg/m³
RCC_CP    = 1000   # J/kgK
EPS_K     = 0.035  # EPS/XPS insulation conductivity, W/mK

# Structural
CONCRETE_E     = 30e9   # Pa
CONCRETE_ALPHA = 10e-6  # /°C
CONCRETE_NU    = 0.2

# Synthetic TMY base data for three cities
CITIES = {
    "Lahore": {
        "lat": 31.5, "lon": 74.3,
        "T_ann": 24.2,
        "summer": {"T_avg": 34.5, "T_amp": 9.5,  "G_max": 1000, "RH": 45, "Tsky_depression": 18},
        "winter": {"T_avg": 12.3, "T_amp": 7.5,  "G_max": 620,  "RH": 65, "Tsky_depression": 12},
        "monthly_Tavg": [12.3, 15.2, 21.2, 27.8, 32.2, 34.5, 33.2, 32.0, 30.1, 26.0, 19.5, 13.8],
    },
    "Islamabad": {
        "lat": 33.7, "lon": 73.1,
        "T_ann": 21.2,
        "summer": {"T_avg": 30.5, "T_amp": 9.0,  "G_max": 980,  "RH": 55, "Tsky_depression": 16},
        "winter": {"T_avg":  9.5, "T_amp": 7.0,  "G_max": 580,  "RH": 70, "Tsky_depression": 11},
        "monthly_Tavg": [9.5, 12.1, 17.2, 23.0, 28.0, 30.5, 30.2, 29.0, 27.1, 22.5, 16.5, 11.0],
    },
    "Quetta": {
        "lat": 30.2, "lon": 67.0,
        "T_ann": 15.6,
        "summer": {"T_avg": 26.0, "T_amp": 13.0, "G_max": 1050, "RH": 25, "Tsky_depression": 22},
        "winter": {"T_avg":  4.0, "T_amp":  8.5, "G_max": 550,  "RH": 45, "Tsky_depression": 15},
        "monthly_Tavg": [4.0, 6.5, 11.5, 17.5, 22.5, 26.0, 27.5, 26.0, 21.0, 15.5, 9.5, 5.5],
    },
}

ROOF_TYPES = {
    "Conventional_RCC": {"Rsol": 0.20, "emIR": 0.90, "desc": "Dark RCC, asphalt finish"},
    "PDRC":             {"Rsol": 0.92, "emIR": 0.94, "desc": "WPC + BaSO4 400 nm 10 % vol"},
    "PDRC_High":        {"Rsol": 0.95, "emIR": 0.96, "desc": "Optimised high-reflectivity"},
    "PCM_PDRC":         {"Rsol": 0.90, "emIR": 0.94, "Tm": 25, "L": 200e3,
                         "desc": "PCM 25 °C 200 kJ/kg + PDRC"},
}


def generate_diurnal_temperature(T_avg, T_amp, hours=72, peak_hour=14, noise=0.4, seed=0):
    """72-hour diurnal temperature cycle with a small day-to-day drift."""
    np.random.seed(seed)
    t = np.arange(hours)
    T = T_avg + T_amp * np.sin(2 * np.pi * (t - peak_hour + 6) / 24)
    T += 0.8 * np.sin(2 * np.pi * t / 72)
    T += np.random.normal(0, noise, hours)
    return t, T


def generate_solar_irradiance(G_max, hours=72, sunrise=5.5, sunset=19.0,
                               cloud_factor=0.05, seed=1):
    np.random.seed(seed)
    t = np.arange(hours)
    hour_of_day = t % 24
    G = np.zeros_like(t, dtype=float)
    for i, h in enumerate(hour_of_day):
        if sunrise < h < sunset:
            fraction = (h - sunrise) / (sunset - sunrise)
            G[i] = G_max * np.sin(np.pi * fraction) ** 1.2
    G += np.random.normal(0, G_max * cloud_factor * 0.2, hours)
    G = np.clip(G, 0, G_max * 1.05)
    return G


def sky_temperature(T_amb_C, depression):
    """Sky effective temperature using a fixed depression from ambient (Brutsaert-style)."""
    T_sky_K = (T_amb_C + 273.15) - depression
    return T_sky_K - 273.15


def solve_surface_temp(T_amb_C, G, Rsol, emIR, h_conv=8.0, T_sky_C=None,
                        q_cond_guess=0, T_surf_init=None):
    """
    Iterative Newton solve for steady-state surface energy balance:
        (1 - Rsol)*G + h_conv*(T_amb - T_surf)
        + emIR*sigma*(T_sky⁴ - T_surf⁴) - q_cond = 0
    """
    if T_sky_C is None:
        T_sky_C = T_amb_C - 15
    T_sky_K = T_sky_C + 273.15

    if T_surf_init is None:
        T_surf = T_amb_C + (1 - Rsol) * G / (h_conv + 4 * emIR * SIGMA * (T_amb_C + 273.15) ** 3)
    else:
        T_surf = T_surf_init

    for _ in range(50):
        Ts_K = T_surf + 273.15
        f  = (1 - Rsol) * G + h_conv * (T_amb_C - T_surf) + emIR * SIGMA * (T_sky_K**4 - Ts_K**4) - q_cond_guess
        df = -h_conv - 4 * emIR * SIGMA * Ts_K**3
        T_surf -= f / df
        if abs(f / df) < 1e-4:
            break
    return T_surf


def generate_8760_weather(city_name="Lahore", seed=0):
    """
    Synthetic 8760-hour weather for annual energy calculations.
    Interpolates monthly mean temperatures to hourly, adds diurnal variation
    and a simplified clear-sky solar model.
    """
    np.random.seed(seed)
    city    = CITIES[city_name]
    monthly = city["monthly_Tavg"]

    days      = np.arange(365)
    month_mid = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
    T_daily   = np.interp(days, month_mid, monthly, period=365)

    hours        = np.arange(8760)
    day_of_year  = hours // 24
    hod          = hours % 24
    T_avg_day    = T_daily[day_of_year]

    amp = 8 + 2 * np.sin(2 * np.pi * day_of_year / 365)
    if city_name == "Quetta":
        amp = 10 + 3 * np.sin(2 * np.pi * day_of_year / 365)

    T_hour  = T_avg_day + amp * np.sin(2 * np.pi * (hod - 14 + 6) / 24)
    T_hour += np.random.normal(0, 0.8, 8760)

    decl        = -23.45 * np.cos(2 * np.pi * (day_of_year + 10) / 365)
    G_noon_max  = city["summer"]["G_max"] * (0.75 + 0.25 * np.cos(2 * np.pi * (day_of_year - 172) / 365))
    if city_name == "Quetta":
        G_noon_max *= 1.05

    G = np.zeros(8760)
    for i in range(8760):
        h = hod[i]
        if 6 < h < 18.5:
            frac = (h - 6) / 12.5
            G[i] = G_noon_max[i] * np.sin(np.pi * frac) * max(0.2, np.cos(np.radians(decl[i])))

    G     = np.clip(G + np.random.normal(0, 30, 8760), 0, 1100)
    T_sky = T_hour - city["summer"]["Tsky_depression"]

    return pd.DataFrame({
        "hour":  hours,
        "T_amb": T_hour,
        "G":     G,
        "T_sky": T_sky,
        "month": (day_of_year // 30).clip(0, 11) + 1,
    })
