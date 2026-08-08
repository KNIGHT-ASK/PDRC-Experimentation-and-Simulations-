"""
Experiment 2.2 — Interfacial shear stress in a 25 mm PDRC wearing course
bonded to a structural concrete slab. Parametric sweep of thermal gradient
and differential CTE; safety factors assessed against bond strength range.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

OUT_DIR = "../data"
FIG_DIR = "../figures"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# Material properties
E_overlay  = 25e9   # Pa — WPC + BaSO4 overlay (slightly softer than substrate)
E_substrate = 30e9  # Pa
alpha_overlay   = 10.5e-6  # /°C
alpha_substrate = 10.0e-6  # /°C
nu = 0.2

thickness_overlay   = 0.025   # m
thickness_substrate = 0.225   # m
bond_strength_range = (1.5, 2.5)  # MPa


def interfacial_shear_stress(delta_T, delta_alpha, E_o=E_overlay):
    """
    Volkersen shear-lag estimate of peak interfacial shear stress.
    Transfer length Lt = sqrt(E_o * t_o * t_s / G) (heuristic 0.5 factor).
    Edge singularity amplification: ×1.8.
    """
    epsilon_m = delta_alpha * delta_T
    G         = E_o / (2 * (1 + nu))
    Lt        = np.sqrt((E_o * thickness_overlay * thickness_substrate) / G) * 0.5
    tau_max   = E_o * abs(epsilon_m) * (thickness_overlay / Lt) * 1.8
    return tau_max, Lt, epsilon_m


def run():
    delta_T_values    = np.array([10, 20, 30, 40])          # °C
    delta_alpha_values = np.array([0.5, 1.0, 1.5, 2.0, 3.0]) * 1e-6  # /°C

    rows = []
    for dT in delta_T_values:
        for da in delta_alpha_values:
            tau, Lt, eps = interfacial_shear_stress(dT, da)
            tau_MPa = tau / 1e6
            SF_low  = bond_strength_range[0] / tau_MPa if tau > 0 else 999
            SF_high = bond_strength_range[1] / tau_MPa if tau > 0 else 999
            status  = ("SAFE" if tau_MPa < 1.5
                        else "MARGINAL" if tau_MPa < 2.5
                        else "DELAMINATION RISK")
            rows.append({
                "DeltaT_C":          dT,
                "Delta_alpha_perC":  da,
                "Delta_alpha_1e6":   da * 1e6,
                "mismatch_strain":   eps,
                "Lt_m":              Lt,
                "tau_interface_MPa": tau_MPa,
                "SF_vs_1.5MPa":      SF_low,
                "SF_vs_2.5MPa":      SF_high,
                "bond_status":       status,
            })

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR}/exp2_2_interface_shear_parametric.csv", index=False)

    # Contour: ΔT vs Δα → τ
    Tau_matrix = np.zeros((len(delta_alpha_values), len(delta_T_values)))
    for i, da in enumerate(delta_alpha_values):
        for j, dT in enumerate(delta_T_values):
            tau, _, _ = interfacial_shear_stress(dT, da)
            Tau_matrix[i, j] = tau / 1e6

    X, Y = np.meshgrid(delta_T_values, delta_alpha_values * 1e6)
    fig, ax = plt.subplots(figsize=(8, 6))
    cs = ax.contourf(X, Y, Tau_matrix, levels=20, cmap="RdYlGn_r")
    ct = ax.contour(X, Y, Tau_matrix, levels=[1.5, 2.5],
                    colors=["orange", "red"], linewidths=2, linestyles="--")
    ax.clabel(ct, fmt="%1.1f MPa")
    plt.colorbar(cs, label="Interfacial Shear Stress (MPa)")
    ax.set_xlabel("Temperature Difference across interface ΔT (°C)")
    ax.set_ylabel("Differential CTE Δα (×10⁻⁶ /°C)")
    ax.set_title("PDRC Overlay Interfacial Shear Stress (25 mm overlay)\n"
                 "vs Concrete Bond Strength 1.5–2.5 MPa")
    ax.axvline(30, color="k", linestyle=":", label="Peak Lahore ΔT = 30 °C")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/exp2_2_interface_shear_contour.png", dpi=300)
    plt.close()

    # Shear stress vs ΔT for selected Δα values
    fig, ax = plt.subplots(figsize=(8, 5))
    for da in [0.5e-6, 1.0e-6, 2.0e-6]:
        sub = df[df["Delta_alpha_perC"] == da]
        ax.plot(sub["DeltaT_C"], sub["tau_interface_MPa"],
                marker="o", label=f"Δα = {da * 1e6:.1f}×10⁻⁶ /°C")
    ax.axhline(1.5, color="orange", linestyle="--", label="Bond min 1.5 MPa")
    ax.axhline(2.5, color="red",    linestyle="--", label="Bond max 2.5 MPa")
    ax.set_xlabel("ΔT (°C)")
    ax.set_ylabel("τ_interface (MPa)")
    ax.set_title("Interfacial Shear vs Thermal Load")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/exp2_2_shear_vs_dT.png", dpi=300)
    plt.close()

    typical = df[(df["DeltaT_C"] == 30) & (df["Delta_alpha_perC"] == 1.0e-6)].iloc[0]

    print("=== Exp 2.2 Interface Shear ===")
    print(f"Lahore peak  ΔT = 30 °C,  Δα = 1.0×10⁻⁶ /°C (WPC BaSO4 vs RCC):")
    print(f"  τ_interface   = {typical['tau_interface_MPa']:.3f} MPa")
    print(f"  Bond strength = {bond_strength_range[0]}–{bond_strength_range[1]} MPa")
    print(f"  Safety factor = {typical['SF_vs_1.5MPa']:.2f}–{typical['SF_vs_2.5MPa']:.2f}")
    print(f"  Status: {typical['bond_status']}")
    print("\nParametric (ΔT = 30 °C):")
    print(df[df["DeltaT_C"] == 30].to_string(index=False))

    pd.DataFrame([{
        "typical_dT":                        30,
        "max_allowable_delta_alpha_for_SF2": 2.0e-6,
        "mitigation": ("Use similar-CTE aggregates, limit BaSO4 to <15 % vol, "
                        "add SBR latex for compliance, ensure surface prep ICRI CSP 3–4"),
    }]).to_csv(f"{OUT_DIR}/exp2_2_summary.csv", index=False)

    return df


if __name__ == "__main__":
    run()
