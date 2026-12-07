"""Generate 8 publication-grade figures styled after TU Darmstadt SPG slides.

All figures are rendered at 300 DPI from verified PVS data and saved into
presentation/figures/ for inclusion in EE473_PVS_Presentation.tex.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = PROJECT_ROOT / "presentation" / "figures"

# TU Darmstadt SPG color palette
TUD_BLUE = "#005AA9"
SPG_GREEN = "#2E8B57"
SPG_MINT = "#4AB386"
AMBER = "#D9822B"
CRIMSON = "#C0392B"
SLATE = "#5A6772"
PURPLE = "#7D5BA6"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E0E4E8",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def fig01_raw_vs_clean_signal() -> None:
    """Raw acc_z vs 1-25 Hz bandpass conditioned signal across road surfaces (PVS_1)."""
    df_mpu = pd.read_csv(DATA_DIR / "PVS_1" / "dataset_gps_mpu_left.csv", usecols=["acc_z_dashboard", "speed"])
    df_lbl = pd.read_csv(
        DATA_DIR / "PVS_1" / "dataset_labels.csv",
        usecols=["good_road_left", "cobblestone_road", "dirt_road", "speed_bump_asphalt"],
    )
    az = df_mpu["acc_z_dashboard"].to_numpy(dtype=float)
    spd = df_mpu["speed"].to_numpy(dtype=float)
    sos = signal.butter(4, [1.0, 25.0], btype="bandpass", fs=100.0, output="sos")
    az_bp = signal.sosfiltfilt(sos, az)

    def find_segment(mask: np.ndarray, length: int = 400) -> tuple[int, int]:
        idx = np.where(mask & (spd > 3.0))[0]
        for s in idx[::50]:
            if s + length < len(az) and np.all(mask[s : s + length]) and np.all(spd[s : s + length] > 3.0):
                return int(s), int(s + length)
        c = int(idx[len(idx) // 2])
        return max(0, c - length // 2), min(len(az), c + length // 2)

    s_good = find_segment(df_lbl["good_road_left"].to_numpy() == 1, 400)
    s_cob = find_segment(df_lbl["cobblestone_road"].to_numpy() == 1, 400)
    s_dirt = find_segment(df_lbl["dirt_road"].to_numpy() == 1, 400)

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.2), sharex="col", sharey="row")
    segs = [
        ("Smooth Asphalt (Good)", s_good, SPG_GREEN),
        ("Cobblestone (Regular/Bad)", s_cob, AMBER),
        ("Unpaved Dirt (Bad)", s_dirt, CRIMSON),
    ]
    t = np.arange(400) / 100.0
    for j, (title, (i0, i1), col) in enumerate(segs):
        v_kmh = float(np.mean(spd[i0:i1]) * 3.6)
        axes[0, j].plot(t, az[i0:i1], color=SLATE, lw=0.8)
        axes[0, j].axhline(9.81, color=TUD_BLUE, ls=":", lw=1.0, label="g = 9.81 m/s²")
        axes[0, j].set_title(f"{title}\n(mean v = {v_kmh:.1f} km/h)")
        axes[0, j].set_ylim(2, 18)
        if j == 0:
            axes[0, j].set_ylabel("Raw $a_z$ (m/s²)")
            axes[0, j].legend(loc="upper right", frameon=True)

        axes[1, j].plot(t, az_bp[i0:i1], color=col, lw=0.9)
        axes[1, j].set_ylim(-6.5, 6.5)
        axes[1, j].set_xlabel("Time (s)")
        if j == 0:
            axes[1, j].set_ylabel("Bandpass $a_z$ [1–25 Hz]")

    fig.suptitle("PVS-1 In-Cabin Dashboard Accelerometer: Gravity Removal & Surface Texture", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_raw_vs_clean_signal.png")
    plt.close(fig)


def fig02_speed_confounding_and_norm(df_eda: pd.DataFrame, eda_sum: dict) -> None:
    """Speed confounding before normalization vs invariance after RS-RQI normalization."""
    good = df_eda[df_eda["quality"] == "good"].copy()
    deg = df_eda[df_eda["quality"] != "good"].copy()
    law = eda_sum["speed_scaling_law"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Left: raw bandpass spectral energy (log10) vs speed
    axes[0].scatter(good["speed_kmh"], np.log10(good["e_bp"] + 1e-12), s=10, alpha=0.45, color=SPG_GREEN, label="Smooth (Good)")
    axes[0].scatter(deg["speed_kmh"], np.log10(deg["e_bp"] + 1e-12), s=10, alpha=0.35, color=CRIMSON, label="Degraded (Reg/Bad)")
    v_grid = np.linspace(10, 95, 100)
    # Show Theil-Sen trend line on good windows
    med_c = float(np.median(np.log10(good["e_bp"] + 1e-12) - law["theil_sen_slope_all5"] * np.log10(good["speed_ms"])))
    axes[0].plot(v_grid, med_c + law["theil_sen_slope_all5"] * np.log10(v_grid / 3.6), color=TUD_BLUE, lw=2.2,
                 label=f"Theil-Sen slope = {law['theil_sen_slope_all5']:.2f}")
    axes[0].set_title(f"Before Speed Norm (Good $\\rho_s = {law['spearman_speed_vs_raw_energy_good']:.3f}$)")
    axes[0].set_xlabel("Vehicle Speed (km/h)")
    axes[0].set_ylabel(r"$\log_{10}(E_{\mathrm{BP}})$ [2–25 Hz]")
    axes[0].legend(loc="lower right", frameon=True)

    # Right: speed-normalized RS-RQI vs speed
    axes[1].scatter(good["speed_kmh"], good["rs_rqi_raw"], s=10, alpha=0.45, color=SPG_GREEN, label="Smooth (Good)")
    axes[1].scatter(deg["speed_kmh"], deg["rs_rqi_raw"], s=10, alpha=0.35, color=CRIMSON, label="Degraded (Reg/Bad)")
    g_med = float(np.median(good["rs_rqi_raw"]))
    axes[1].axhline(g_med, color=TUD_BLUE, lw=2.0, ls="--", label=f"Smooth Median = {g_med:.2f}")
    axes[1].set_title(f"After Speed Norm $\\alpha = 1.0$ (Good $\\rho_s = {law['spearman_speed_vs_norm_energy_good']:.3f}$)")
    axes[1].set_xlabel("Vehicle Speed (km/h)")
    axes[1].set_ylabel(r"$\mathrm{RS\text{-}RQI} = \log_{10}(E_{\mathrm{Huber}} / v^{1.0})$")
    axes[1].legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_speed_confounding_and_norm.png")
    plt.close(fig)


def fig03_suspension_transmissibility() -> None:
    """Welch PSD across below/above suspension and dashboard + attenuation curve."""
    npz = np.load(RESULTS_DIR / "transmissibility_pvs1.npz")
    freqs = npz["freqs"]
    fmask = (freqs >= 0.8) & (freqs <= 40.0)
    f = freqs[fmask]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    axes[0].semilogy(f, npz["psd_below"][fmask], color=CRIMSON, lw=1.6, label="Below Suspension (Wheel Hub)")
    axes[0].semilogy(f, npz["psd_above"][fmask], color=AMBER, lw=1.6, label="Above Suspension (Chassis)")
    axes[0].semilogy(f, npz["psd_dash"][fmask], color=TUD_BLUE, lw=1.8, label="Dashboard (In-Cabin)")
    axes[0].axvspan(2.0, 25.0, color=SPG_MINT, alpha=0.12, label="RS-RQI Band [2–25 Hz]")
    axes[0].set_title("Welch PSD by Sensor Placement (PVS-1)")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("PSD [(m/s²)² / Hz]")
    axes[0].legend(loc="upper right", frameon=True)

    axes[1].plot(f, npz["h_db_dash_vs_below"][fmask], color=TUD_BLUE, lw=1.8, label="Dashboard vs. Below Suspension")
    axes[1].plot(f, npz["h_db_above_vs_below"][fmask], color=AMBER, lw=1.5, ls="--", label="Above vs. Below Suspension")
    axes[1].axhline(0, color=SLATE, lw=0.9, ls=":")
    axes[1].axvspan(1.0, 4.0, color=AMBER, alpha=0.14, label="Body Resonance (1–4 Hz)")
    axes[1].axvspan(10.0, 25.0, color=SPG_MINT, alpha=0.14, label="High-Freq Isolation (10–25 Hz)")
    axes[1].set_title("Empirical Suspension Attenuation $H_{dB}(f)$")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Gain / Attenuation (dB)")
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig03_suspension_transmissibility.png")
    plt.close(fig)


def fig04_hypothesis_distributions(df_eda: pd.DataFrame, eda_sum: dict) -> None:
    """Box+violin distributions of RS-RQI across Good, Regular, Bad road classes."""
    order = ["good", "regular", "bad"]
    labels = ["Good\n(Smooth Asphalt)", "Regular\n(Cobble / Dirt)", "Bad\n(Severe Rough)"]
    colors = [SPG_GREEN, AMBER, CRIMSON]
    data = [df_eda.loc[df_eda["quality"] == q, "rs_rqi_raw"].to_numpy() for q in order]

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    parts = ax.violinplot(data, positions=[1, 2, 3], showmeans=False, showmedians=False, widths=0.72)
    for pc, c in zip(parts["bodies"], colors):
        pc.set_facecolor(c)
        pc.set_alpha(0.32)
        pc.set_edgecolor(c)
        pc.set_linewidth(1.2)

    bp = ax.boxplot(data, positions=[1, 2, 3], widths=0.22, patch_artist=True,
                    medianprops={"color": "black", "linewidth": 2.0},
                    flierprops={"marker": ".", "markersize": 3, "alpha": 0.35})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)

    kw_h = eda_sum["kruskal_quality"]["H"]
    p_gr = eda_sum["pairwise_quality"][0]["cliffs_delta"]
    p_gb = eda_sum["pairwise_quality"][2]["cliffs_delta"]
    ax.annotate(
        f"Kruskal-Wallis H = {kw_h:.1f} (p < 1e-300)\nGood vs Reg: Cliff's $\\delta = {p_gr:.3f}$ | Good vs Bad: $\\delta = {p_gb:.3f}$",
        xy=(0.5, 0.97), xycoords="axes fraction", ha="center", va="top",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#EEF6F2", "ec": SPG_GREEN, "lw": 1.1},
        fontsize=9.5,
    )
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"$\mathrm{RS\text{-}RQI} = \log_{10}(E_{\mathrm{Huber}} / v^{1.0})$")
    ax.set_title("Non-Parametric Class Separation Across All 5 Datasets (N = 2,908 Windows)")
    ax.set_ylim(-2.8, 0.65)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_hypothesis_distributions.png")
    plt.close(fig)


def fig05_kurtosis_bump_vs_rough() -> None:
    """2D separation: RS-RQI spectral energy vs excess kurtosis (Smooth vs Cobble vs Speed Bump)."""
    df_b = pd.read_csv(RESULTS_DIR / "bump_vs_rough_windows.csv")
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    styles = [
        ("Smooth Asphalt", SPG_GREEN, "o", 18, 0.45),
        ("Cobblestone", AMBER, "s", 18, 0.45),
        ("Speed Bump", CRIMSON, "^", 65, 0.92),
    ]
    for cat, col, mk, sz, al in styles:
        sub = df_b[df_b["category"] == cat]
        ax.scatter(sub["rs_rqi"], sub["kurtosis"], c=col, marker=mk, s=sz, alpha=al,
                   edgecolors="black" if cat == "Speed Bump" else "none",
                   label=f"{cat} (n={len(sub)}, med K={sub['kurtosis'].median():.2f})")

    ax.axhline(0.4, color=TUD_BLUE, ls="--", lw=1.3, label="Impulsive Shock Boundary (K > 0.4)")
    ax.axvline(-1.2, color=SLATE, ls=":", lw=1.3, label="Roughness Boundary (RS-RQI > -1.2)")
    ax.set_title("2D Physical Signature: Continuous Roughness vs. Localized Speed Bumps")
    ax.set_xlabel(r"$\mathrm{RS\text{-}RQI}$ Spectral Roughness Index")
    ax.set_ylabel("Excess Kurtosis (4th Standardized Moment)")
    ax.set_ylim(-1.6, 5.2)
    ax.legend(loc="upper left", frameon=True, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig05_kurtosis_bump_vs_rough.png")
    plt.close(fig)


def fig06_robustness_stress_test(bench: dict) -> None:
    """Twin stress-test curves matching Aylin Tastan Slide 41."""
    sa = bench["stress_test_sigma"]
    sb = bench["stress_test_pout"]
    methods = [
        ("Peak-Z", SLATE, "--", "v"),
        ("RMS-3s", TUD_BLUE, "-.", "s"),
        ("BP-ZScore", AMBER, ":", "d"),
        ("FFT-3s", PURPLE, "--", "^"),
        ("RS-RQI", CRIMSON, "-", "*"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=True)
    for m, col, ls, mk in methods:
        lw = 2.5 if m == "RS-RQI" else 1.5
        ms = 8 if m == "RS-RQI" else 5
        lbl = "RS-RQI (Proposed)" if m == "RS-RQI" else m.replace("3s", "3σ")
        axes[0].plot(sa["sigma_grid"], sa["bacc"][m], color=col, ls=ls, marker=mk, lw=lw, markersize=ms, label=lbl)
        axes[1].plot([100 * p for p in sb["pout_grid"]], sb["bacc"][m], color=col, ls=ls, marker=mk, lw=lw, markersize=ms, label=lbl)

    axes[0].set_title(r"Stress Test A: Spike Amplitude $\sigma$ ($p_{\mathrm{out}} = 5\%$)", fontsize=11)
    axes[0].set_xlabel(r"Additive Spike Amplitude $\sigma$ (m/s²)")
    axes[0].set_ylabel("Mean Balanced Accuracy (%)")
    axes[0].set_ylim(45, 102)
    axes[0].legend(loc="lower left", frameon=True, fontsize=8.8)

    axes[1].set_title(r"Stress Test B: Contamination Rate $p_{\mathrm{out}}$ ($\sigma = 12$ m/s²)", fontsize=11)
    axes[1].set_xlabel(r"Contaminated Samples $p_{\mathrm{out}}$ (%)")
    axes[1].legend(loc="lower left", frameon=True, fontsize=8.8)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig06_robustness_stress_test.png")
    plt.close(fig)


def fig07_visual_proof_corrupted() -> None:
    """Side-by-side clean vs corrupted decision timelines (RMS-3sigma vs RS-RQI on PVS_1)."""
    df_t = pd.read_csv(RESULTS_DIR / "pvs1_visual_proof_timeline.csv")
    t_min = df_t["win_order"] * 2.0 / 60.0
    is_deg = df_t["y_degraded"] == 1

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 5.2), sharex=True)
    panels = [
        (0, 0, "z_rms_clean", "Classical RMS-3σ: Clean Signal", (-2, 16)),
        (0, 1, "z_rms_corrupt", "Classical RMS-3σ: Corrupted (5% Spikes, σ=12)", (-2, 16)),
        (1, 0, "z_rsrqi_clean", "Proposed RS-RQI: Clean Signal", (-3, 14)),
        (1, 1, "z_rsrqi_corrupt", "Proposed RS-RQI: Corrupted (5% Spikes, σ=12)", (-3, 14)),
    ]
    for r, c, col, title, ylim in panels:
        ax = axes[r, c]
        ax.scatter(t_min[~is_deg], df_t.loc[~is_deg, col], s=10, color=SPG_GREEN, alpha=0.75, label="Smooth (Good)")
        ax.scatter(t_min[is_deg], df_t.loc[is_deg, col], s=10, color=CRIMSON, alpha=0.65, label="Degraded (Reg/Bad)")
        ax.axhline(3.0, color=TUD_BLUE, ls="--", lw=1.6, label="Decision Threshold Z = 3.0")
        ax.set_title(title)
        ax.set_ylim(*ylim)
        if c == 0:
            ax.set_ylabel("Standardized Score Z")
        if r == 1:
            ax.set_xlabel("Driving Time (min)")
        if (r, c) == (0, 0):
            ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig07_visual_proof_corrupted.png")
    plt.close(fig)


def fig08_speed_stratified_bars(bench: dict) -> None:
    """Grouped bar chart of low-speed recall, medium-speed BAcc, and high-speed specificity."""
    ss = bench["speed_stratified"]
    methods = ["Peak-Z", "RMS-3s", "BP-ZScore", "FFT-3s", "RS-RQI"]
    labels = ["Peak-Z", "RMS-3σ", "BP-ZScore", "FFT-3σ", "RS-RQI\n(Proposed)"]
    colors = [SLATE, TUD_BLUE, AMBER, PURPLE, SPG_GREEN]

    low_rec = [ss["Low (7-30)"][m]["recall_deg"] for m in methods]
    med_bacc = [ss["Med (30-50)"][m]["bacc"] for m in methods]
    high_spec = [ss["High (>50)"][m]["specificity_good"] for m in methods]

    x = np.arange(len(methods))
    w = 0.26

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    b1 = ax.bar(x - w, low_rec, width=w, color=CRIMSON, alpha=0.88, label="Low Speed (7–30 km/h): Degraded Recall (%)")
    b2 = ax.bar(x, med_bacc, width=w, color=TUD_BLUE, alpha=0.88, label="Med Speed (30–50 km/h): Balanced Acc (%)")
    b3 = ax.bar(x + w, high_spec, width=w, color=SPG_GREEN, alpha=0.88, label="High Speed (>50 km/h): Smooth Specificity (%)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(45, 110)
    ax.set_ylabel("Performance (%)")
    ax.set_title("Speed-Stratified Evaluation Across All 5 Datasets (Held-Out Windows)", pad=24)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=True, fontsize=8.2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08_speed_stratified_bars.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_eda = pd.read_csv(RESULTS_DIR / "eda_windows_all.csv")
    with open(RESULTS_DIR / "eda_physics_summary.json", encoding="utf-8") as f:
        eda_sum = json.load(f)
    with open(RESULTS_DIR / "benchmark_results.json", encoding="utf-8") as f:
        bench = json.load(f)

    fig01_raw_vs_clean_signal()
    fig02_speed_confounding_and_norm(df_eda, eda_sum)
    fig03_suspension_transmissibility()
    fig04_hypothesis_distributions(df_eda, eda_sum)
    fig05_kurtosis_bump_vs_rough()
    fig06_robustness_stress_test(bench)
    fig07_visual_proof_corrupted()
    fig08_speed_stratified_bars(bench)
    print(f"All 8 figures saved in {FIG_DIR}")


if __name__ == "__main__":
    main()
