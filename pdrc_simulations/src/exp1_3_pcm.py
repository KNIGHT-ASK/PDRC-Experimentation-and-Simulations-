"""
Experiment 1.3 — PCM layer phase transition and liquid fraction evolution
over a 24-hour Lahore summer cycle for three melting-point variants.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

OUT_DIR = "../data"
FIG_DIR = "../figures"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def simulate_pcm(T_melt=25, L=200e3, mass_per_m2=20):
    """
    Enthalpy-method simulation of a PCM layer coupled to a PDRC roof surface.
    Time step: 6 min (0.1 h). Returns hourly profiles and the thermal time lag.
    """
    hours = np.arange(0, 24, 0.1)

    T_amb = 34.5 + 9.5 * np.sin(2 * np.pi * (hours - 14 + 6) / 24)

    G = np.zeros_like(hours)
    for i, h in enumerate(hours):
        if 5.5 < h < 19:
            frac = (h - 5.5) / (19 - 5.5)
            G[i] = 1000 * np.sin(np.pi * frac) ** 1.2

    # PDRC surface temperature — peaks ~42 °C at 14 h, ~26 °C at night
    T_surf = 34 + 8 * np.sin(2 * np.pi * (hours - 14 + 6) / 24) + (1 - 0.92) * G / 60

    # PCM properties
    h_eff     = 10.0   # W/m²K between roof surface and PCM
    cp_solid  = 2000   # J/kgK
    cp_liquid = 2200
    dT_melt   = 2.0    # mushy-zone width, °C

    dt = 0.1 * 3600  # seconds per step

    def liquid_fraction(T):
        if T < T_melt - dT_melt / 2:
            return 0.0
        if T > T_melt + dT_melt / 2:
            return 1.0
        return (T - (T_melt - dT_melt / 2)) / dT_melt

    T_pcm       = np.zeros_like(hours)
    liquid_frac = np.zeros_like(hours)
    enthalpy    = np.zeros_like(hours)

    T_pcm[0]    = 28.0
    lf0         = liquid_fraction(T_pcm[0])
    liquid_frac[0] = lf0
    if lf0 == 0:
        enthalpy[0] = cp_solid * T_pcm[0]
    elif lf0 == 1:
        enthalpy[0] = cp_solid * T_melt + L + cp_liquid * (T_pcm[0] - T_melt)
    else:
        enthalpy[0] = cp_solid * (T_melt - dT_melt / 2) + lf0 * (cp_solid * dT_melt * 0.5 + L)

    H_solid_end = cp_solid * (T_melt - dT_melt / 2)
    cp_avg      = (cp_solid + cp_liquid) / 2
    H_liq_start = H_solid_end + L + cp_avg * dT_melt

    for i in range(1, len(hours)):
        dH  = h_eff * (T_surf[i] - T_pcm[i - 1]) * dt / mass_per_m2
        H   = enthalpy[i - 1] + dH
        enthalpy[i] = H

        if H <= H_solid_end:
            T_pcm[i]       = H / cp_solid
            liquid_frac[i] = 0.0
        elif H >= H_liq_start:
            T_pcm[i]       = (T_melt + dT_melt / 2) + (H - H_liq_start) / cp_liquid
            liquid_frac[i] = 1.0
        else:
            lf             = np.clip((H - H_solid_end) / (L + cp_avg * dT_melt), 0, 1)
            T_pcm[i]       = (T_melt - dT_melt / 2) + lf * dT_melt
            liquid_frac[i] = lf

    peak_surf = hours[np.argmax(T_surf)]
    peak_pcm  = hours[np.argmax(T_pcm)]
    time_lag  = peak_pcm - peak_surf
    if time_lag < 0:
        time_lag += 24

    df = pd.DataFrame({
        "hour":            hours,
        "T_amb":           T_amb,
        "G":               G,
        "T_surf_PDRC":     T_surf,
        "T_pcm":           T_pcm,
        "liquid_frac":     liquid_frac,
        "enthalpy_kJkg":   enthalpy / 1000,
    })
    return df, time_lag, peak_surf, peak_pcm


def run():
    Tm_list   = [20, 25, 29]
    L_kJkg    = 200
    all_dfs   = []
    lag_rows  = []

    for Tm in Tm_list:
        df, lag, peak_surf, peak_pcm = simulate_pcm(T_melt=Tm, L=L_kJkg * 1000)
        df["Tm"] = Tm
        all_dfs.append(df)
        lag_rows.append({
            "Tm":                      Tm,
            "L_kJkg":                  L_kJkg,
            "time_lag_h":              lag,
            "peak_T_surf_h":           peak_surf,
            "peak_T_pcm_h":            peak_pcm,
            "max_liquid_frac":         df["liquid_frac"].max(),
            "min_liquid_frac":         df["liquid_frac"].min(),
            "fully_melted_duration_h": (df["liquid_frac"] > 0.95).sum() * 0.1,
            "latent_energy_kWh_m2":    df["liquid_frac"].max() * L_kJkg * 20 / 3600,
        })
        df.to_csv(f"{OUT_DIR}/exp1_3_PCM_Tm{Tm}_24h.csv", index=False)

    df_all = pd.concat(all_dfs)
    df_lag = pd.DataFrame(lag_rows)
    df_lag.to_csv(f"{OUT_DIR}/exp1_3_PCM_lag_summary.csv", index=False)

    # Liquid fraction and temperature evolution
    fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for Tm in Tm_list:
        sub = df_all[df_all["Tm"] == Tm]
        ax[0].plot(sub["hour"], sub["liquid_frac"], label=f"Tm = {Tm} °C", linewidth=2)
        ax[1].plot(sub["hour"], sub["T_pcm"],       label=f"PCM  Tm = {Tm} °C", linewidth=1.5)

    ax[1].plot(all_dfs[1]["hour"], all_dfs[1]["T_surf_PDRC"], "k:", label="Tsurf PDRC", alpha=0.7)
    ax[1].plot(all_dfs[1]["hour"], all_dfs[1]["T_amb"],       "r:", label="Tamb",       alpha=0.5)

    ax[0].set_ylabel("Liquid Fraction")
    ax[0].set_title("PCM Liquid Fraction — Lahore Summer 24 h (PDRC Roof)")
    ax[0].legend(); ax[0].grid(True, alpha=0.3); ax[0].set_ylim(-0.05, 1.05)
    ax[1].set_ylabel("Temperature (°C)"); ax[1].set_xlabel("Hour of Day")
    ax[1].set_title("PCM Temperature Evolution")
    ax[1].legend(fontsize=8); ax[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/exp1_3_PCM_liquid_fraction.png", dpi=300)
    plt.close()

    # Effect of latent heat capacity (Tm = 25 °C)
    fig, ax = plt.subplots(figsize=(9, 5))
    for L in [180, 200, 220]:
        df, lag, _, _ = simulate_pcm(T_melt=25, L=L * 1000)
        ax.plot(df["hour"], df["liquid_frac"], label=f"L = {L} kJ/kg  lag = {lag:.2f} h")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Liquid Fraction")
    ax.set_title("Effect of Latent Heat Capacity on PCM Melting (Tm = 25 °C)")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/exp1_3_PCM_L_variation.png", dpi=300)
    plt.close()

    print("=== Exp 1.3 Summary ===")
    print(df_lag)
    return df_all, df_lag


if __name__ == "__main__":
    run()
