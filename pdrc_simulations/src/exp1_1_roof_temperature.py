"""
Experiment 1.1 — 72-hour roof surface and indoor temperature profiles
for Lahore, Islamabad, and Quetta across summer and winter seasons.
Roof types: Conventional RCC, PDRC, PCM-PDRC hybrid.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os, sys

sys.path.append(os.path.dirname(__file__))
from utils import (CITIES, ROOF_TYPES, generate_diurnal_temperature,
                   generate_solar_irradiance, sky_temperature,
                   solve_surface_temp, SIGMA)

OUT_DIR = "../data"
FIG_DIR = "../figures"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def simulate_roof_temps(city_name, season, roof_type_key, hours=72):
    city   = CITIES[city_name]
    clim   = city[season]
    seed   = hash(city_name + season + roof_type_key) % 10000

    t, T_amb = generate_diurnal_temperature(clim["T_avg"], clim["T_amp"], hours=hours, seed=seed)
    G        = generate_solar_irradiance(clim["G_max"], hours=hours, seed=seed + 1,
                                          cloud_factor=0.03 if season == "summer" else 0.08)
    T_sky    = np.array([sky_temperature(Ta, clim["Tsky_depression"] + np.random.normal(0, 1))
                          for Ta in T_amb])

    Rsol  = ROOF_TYPES[roof_type_key]["Rsol"]
    emIR  = ROOF_TYPES[roof_type_key]["emIR"]

    h_conv = 6.5 + 1.5 * np.sin(2 * np.pi * t / 24) + np.random.normal(0, 0.5, hours)
    h_conv = np.clip(h_conv, 4, 12)

    # Building parameters — 150 mm RCC roof, simple RC indoor model
    U_roof   = 2.5    # W/m²K (uninsulated)
    C_indoor = 250e3  # J/m²K effective thermal mass
    Q_int    = 5.0    # W/m² internal gains
    h_vent   = 4.0    # W/m²K ventilation equivalent

    T_surf   = np.zeros(hours)
    T_indoor = np.zeros(hours)
    T_indoor[0] = clim["T_avg"]

    for i in range(hours):
        T_in_prev = T_indoor[i - 1] if i > 0 else clim["T_avg"]
        T_init    = T_amb[i] + 10 if Rsol < 0.5 else T_amb[i] - 2

        Ts = solve_surface_temp(T_amb[i], G[i], Rsol, emIR,
                                 h_conv=h_conv[i], T_sky_C=T_sky[i],
                                 q_cond_guess=U_roof * 0.3 * T_in_prev,
                                 T_surf_init=T_init)
        for _ in range(3):
            q_cond = U_roof * (Ts - T_in_prev)
            Ts = solve_surface_temp(T_amb[i], G[i], Rsol, emIR,
                                     h_conv=h_conv[i], T_sky_C=T_sky[i],
                                     q_cond_guess=q_cond)
        T_surf[i] = Ts

        q_roof = U_roof * (Ts - T_in_prev)
        if roof_type_key == "PCM_PDRC":
            Tm  = ROOF_TYPES[roof_type_key]["Tm"]
            pcm = np.exp(-((Ts - Tm) / 3) ** 2)
            q_roof_eff = q_roof * (1 - 0.35 * pcm)
        else:
            q_roof_eff = q_roof

        if i > 0:
            dTdt       = (q_roof_eff + Q_int - h_vent * (T_in_prev - T_amb[i])) / C_indoor * 3600
            T_indoor[i] = T_in_prev + dTdt
        else:
            T_indoor[i] = T_indoor[0] + q_roof_eff / C_indoor * 3600

    dT_sub = T_amb - T_surf
    night_mask = G < 10

    if np.any(night_mask):
        max_subambient_night = np.max(dT_sub[night_mask])
        min_Tsurf            = np.min(T_surf[night_mask])
    else:
        max_subambient_night = np.max(dT_sub)
        min_Tsurf            = np.min(T_surf)

    delta_T_winter_drop  = np.mean(T_amb - T_surf) if season == "winter" else 0
    delta_T_summer_max   = (np.max(dT_sub) if season == "summer"
                             else np.max(dT_sub[night_mask]) if np.any(night_mask)
                             else 0)

    df = pd.DataFrame({
        "hour":         t,
        "T_amb":        T_amb,
        "G":            G,
        "T_sky":        T_sky,
        "T_surf":       T_surf,
        "T_indoor":     T_indoor,
        "h_conv":       h_conv,
        "dT_subambient": dT_sub,
    })

    metrics = {
        "city":                           city_name,
        "season":                         season,
        "roof":                           roof_type_key,
        "Rsol":                           Rsol,
        "emIR":                           emIR,
        "T_surf_max":                     np.max(T_surf),
        "T_surf_min":                     min_Tsurf,
        "T_indoor_max":                   np.max(T_indoor),
        "T_indoor_min":                   np.min(T_indoor),
        "DeltaT_summer_max":              delta_T_summer_max,
        "DeltaT_winter_drop_avg":         delta_T_winter_drop,
        "max_subambient_night":           max_subambient_night,
        "avg_day_Tsurf_reduction_vs_conventional": None,
    }
    return df, metrics


def run_all():
    all_metrics = []

    for city in ["Lahore", "Islamabad", "Quetta"]:
        for season in ["summer", "winter"]:
            dfs, mets = {}, {}
            for roof in ["Conventional_RCC", "PDRC", "PCM_PDRC"]:
                df, met = simulate_roof_temps(city, season, roof, hours=72)
                dfs[roof] = df
                mets[roof] = met
                df.to_csv(f"{OUT_DIR}/exp1_1_{city}_{season}_{roof}_72h.csv", index=False)
                all_metrics.append(met)

            conv_mean = dfs["Conventional_RCC"]["T_surf"].mean()
            for roof in dfs:
                mets[roof]["avg_Tsurf"]         = dfs[roof]["T_surf"].mean()
                mets[roof]["reduction_vs_conv"] = conv_mean - mets[roof]["avg_Tsurf"]

            fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
            for roof, style in zip(["Conventional_RCC", "PDRC", "PCM_PDRC"], ["r-", "b-", "g--"]):
                df = dfs[roof]
                axes[0].plot(df["hour"], df["T_surf"],   style,
                             label=f'{roof} Tsurf (Rsol={ROOF_TYPES[roof]["Rsol"]})', linewidth=1.8)
                axes[1].plot(df["hour"], df["T_indoor"], style,
                             label=f'{roof} Tindoor',                                 linewidth=1.8)

            ax0_twin = axes[0].twinx()
            ax0_twin.plot(dfs["Conventional_RCC"]["hour"], dfs["Conventional_RCC"]["T_amb"],
                          "k:", label="T_amb", alpha=0.7)
            ax0_twin.plot(dfs["Conventional_RCC"]["hour"], dfs["Conventional_RCC"]["G"] / 50,
                          "orange", linestyle=":", alpha=0.4, label="G/50")

            axes[0].set_ylabel("Surface Temp (°C)")
            axes[1].set_ylabel("Indoor Operative Temp (°C)")
            axes[1].set_xlabel("Hour (0–72)")
            axes[0].set_title(f"{city} – {season.capitalize()} – 72 h Roof & Indoor Temperature")
            axes[0].legend(loc="upper left", fontsize=8)
            axes[1].legend(loc="upper left", fontsize=8)
            axes[0].grid(True, alpha=0.3)
            axes[1].grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f"{FIG_DIR}/exp1_1_{city}_{season}_72h.png", dpi=300)
            plt.close()

    dfm = pd.DataFrame(all_metrics)
    dfm.to_csv(f"{OUT_DIR}/exp1_1_metrics_summary.csv", index=False)

    print("=== Exp 1.1 Key Metrics ===")
    for city in ["Lahore", "Islamabad", "Quetta"]:
        sub = dfm[(dfm["city"] == city) & (dfm["season"] == "summer")]
        print(f"\n{city} SUMMER:")
        for _, row in sub.iterrows():
            print(f"  {row['roof']}: Tsurf_max={row['T_surf_max']:.1f} °C  "
                  f"Tsurf_min={row['T_surf_min']:.1f} °C  "
                  f"Tindoor_max={row['T_indoor_max']:.1f} °C  "
                  f"ΔT_sub_max={row['DeltaT_summer_max']:.1f} °C  "
                  f"reduction={row['reduction_vs_conv']:.1f} °C")

        subw = dfm[(dfm["city"] == city) & (dfm["season"] == "winter")]
        print(f"{city} WINTER:")
        for _, row in subw.iterrows():
            print(f"  {row['roof']}: Tsurf_avg={row['avg_Tsurf']:.1f} °C  "
                  f"ΔT_winter_avg={row['DeltaT_winter_drop_avg']:.1f} °C")

    return dfm


if __name__ == "__main__":
    run_all()
