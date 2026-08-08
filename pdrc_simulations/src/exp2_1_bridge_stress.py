"""
Experiment 2.1 — Vertical temperature distribution and thermal stress
through a 250 mm bridge deck: conventional dark asphalt vs PDRC-treated.
Peak summer conditions based on Lahore/Multan field data.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

OUT_DIR = "../data"
FIG_DIR = "../figures"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

E     = 30e9    # Pa
alpha = 10e-6   # /°C
nu    = 0.2
deck_thickness = 0.250  # m


def temperature_profile_through_deck(T_top, T_bottom=35, shape="nonlinear"):
    """
    Temperature distribution from surface (y = 0) to soffit (y = 250 mm).
    'nonlinear_dark': exponential decay typical of dark asphalt (delta ~ 60 mm).
    'pdrc': near-linear with a small 2 °C bump at the surface.
    """
    y = np.linspace(0, deck_thickness, 51)
    if shape == "nonlinear_dark":
        delta = 0.06
        T = T_bottom + (T_top - T_bottom) * np.exp(-y / delta)
    elif shape == "pdrc":
        T_lin = T_top - (T_top - T_bottom) * (y / deck_thickness)
        T = T_lin + 2 * np.exp(-y / 0.04)
    else:
        T = T_bottom + (T_top - T_bottom) * (1 - y / deck_thickness)
    return y, T


def thermal_stress_self_equilibrating(y, T, T_ref=None, E_mod=E, alpha_cte=alpha):
    """
    Self-equilibrating (free deck) and fully restrained biaxial thermal stresses.
    Plane-sections-remain-plane assumption; neutral axis at mid-depth.
    """
    h   = deck_thickness
    z   = y - h / 2

    T_avg = np.trapz(T, y) / h
    M_T   = np.trapz(T * z, y)
    I     = h**3 / 12

    kappa    = alpha_cte * M_T / I
    epsilon0 = alpha_cte * T_avg
    sigma    = E_mod * (epsilon0 + kappa * z - alpha_cte * T)

    T_ref_val          = T_ref if T_ref is not None else T_avg
    sigma_restrained   = -E_mod * alpha_cte * (T - T_ref_val) / (1 - nu)

    return T_avg, M_T, sigma, sigma_restrained


def run():
    cases = [
        {"name": "Conventional Dark Asphalt", "T_top": 75, "T_bottom": 38, "shape": "nonlinear_dark"},
        {"name": "PDRC Treated Deck",          "T_top": 50, "T_bottom": 35, "shape": "pdrc"},
    ]

    results      = []
    all_profiles = []

    for case in cases:
        y, T = temperature_profile_through_deck(case["T_top"], case["T_bottom"], shape=case["shape"])
        T_avg, M_T, sigma_free, sigma_rest = thermal_stress_self_equilibrating(y, T, T_ref=30)

        gradient_top_50mm = (T[0] - T[np.argmin(np.abs(y - 0.05))]) / 0.05

        df = pd.DataFrame({
            "y_mm":                y * 1000,
            "z_mm":                (y - deck_thickness / 2) * 1000,
            "T_C":                 T,
            "sigma_free_MPa":      sigma_free / 1e6,
            "sigma_restrained_MPa": sigma_rest / 1e6,
            "case":                case["name"],
        })
        all_profiles.append(df)
        df.to_csv(f"{OUT_DIR}/exp2_1_{case['name'].replace(' ', '_')}_profile.csv", index=False)

        results.append({
            "case":                                 case["name"],
            "T_top":                                case["T_top"],
            "T_bottom":                             case["T_bottom"],
            "T_avg":                                T_avg,
            "gradient_top_50mm_C_per_m":           gradient_top_50mm,
            "gradient_full_C_per_m":               (case["T_top"] - case["T_bottom"]) / deck_thickness,
            "sigma_free_max_tensile_MPa":           np.max(sigma_free) / 1e6,
            "sigma_free_max_compressive_MPa":       np.min(sigma_free) / 1e6,
            "sigma_restrained_max_tensile_MPa":     np.max(sigma_rest) / 1e6,
            "sigma_restrained_max_compressive_MPa": np.min(sigma_rest) / 1e6,
            "M_T":                                  M_T,
        })

    df_results = pd.DataFrame(results)
    df_results.to_csv(f"{OUT_DIR}/exp2_1_thermal_stress_metrics.csv", index=False)
    pd.concat(all_profiles).to_csv(f"{OUT_DIR}/exp2_1_all_profiles.csv", index=False)

    # Temperature and stress profiles side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for df in all_profiles:
        label = df["case"].iloc[0]
        mkr   = "o" if "Conventional" in label else "s"
        axes[0].plot(df["T_C"],               df["y_mm"], label=label, linewidth=2, marker=mkr, markevery=5)
        axes[1].plot(df["sigma_free_MPa"],     df["y_mm"], label=label + " (free)",       linewidth=2)
        axes[1].plot(df["sigma_restrained_MPa"], df["y_mm"], linestyle="--",
                     label=label + " (restrained)", alpha=0.7)

    axes[0].set_ylabel("Depth from surface (mm)")
    axes[0].set_xlabel("Temperature (°C)")
    axes[0].set_title("Vertical Temperature Distribution — Bridge Deck (Peak Summer)")
    axes[0].invert_yaxis(); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Thermal Stress σ (MPa)  —  Tensile + / Compressive −")
    axes[1].set_title("Self-Equilibrating & Restrained Thermal Stress")
    axes[1].axvline(0, color="k", linewidth=0.8)
    axes[1].legend(fontsize=7); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/exp2_1_bridge_thermal_stress.png", dpi=300)
    plt.close()

    # Gradient-only plot for the paper
    fig, ax = plt.subplots(figsize=(7, 6))
    for df in all_profiles:
        ax.plot(df["T_C"], df["y_mm"], label=df["case"].iloc[0], linewidth=2)
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Depth y (mm)")
    ax.set_title("Bridge Deck Thermal Gradient — 250 mm Deck")
    ax.invert_yaxis(); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/exp2_1_gradient_only.png", dpi=300)
    plt.close()

    print("=== Exp 2.1 Bridge Deck ===")
    print(df_results.to_string(index=False))
    for _, row in df_results.iterrows():
        status = "SAFE" if row["sigma_free_max_tensile_MPa"] < 3.0 else "CRACK RISK"
        print(f"\n{row['case']}:")
        print(f"  Top 50 mm gradient: {row['gradient_top_50mm_C_per_m']:.0f} °C/m")
        print(f"  Free max tensile: {row['sigma_free_max_tensile_MPa']:.2f} MPa  "
              f"(limit 3.5 MPa) → {status}")
        print(f"  Restrained max compressive: {row['sigma_restrained_max_compressive_MPa']:.2f} MPa")

    return df_results, pd.concat(all_profiles)


if __name__ == "__main__":
    run()
