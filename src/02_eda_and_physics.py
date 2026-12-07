"""Exploratory Physics, Data Hygiene Audit, and Non-Parametric Hypothesis Testing.

Pure Data Science & Signal Processing (Zero ML) on PVS 1, 2, 3, 4, 7:
  1. Data hygiene audit (sampling rate, NaNs, flatlines, standstill speed < 2 m/s).
  2. Normality diagnostics (Shapiro-Wilk, D'Agostino-Pearson K^2, skewness, kurtosis).
  3. ISO 8608 speed-vibration scaling law via robust Theil-Sen log-log regression.
  4. Suspension transmissibility Welch PSD (below vs. above vs. dashboard on PVS 1).
  5. Kruskal-Wallis & pairwise Mann-Whitney U tests with Bonferroni & BH-FDR + Cliff's delta.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
SUBSETS = [1, 2, 3, 4, 7]

WINDOW_SEC = 2.0
FS_NOMINAL = 100.0
W_SAMPLES = int(WINDOW_SEC * FS_NOMINAL)
MIN_SPEED_MS = 2.0  # ~7.2 km/h (exclude standstill / crawl)


def madn(x: np.ndarray) -> float:
    """Normalized Median Absolute Deviation (consistent with Gaussian sigma)."""
    med = np.median(x)
    return float(1.4826 * np.median(np.abs(x - med)))


def huber_psi(u: np.ndarray, c: float = 2.5) -> np.ndarray:
    """Huber score function bounding extreme residuals."""
    return np.where(np.abs(u) <= c, u, c * np.sign(u))


def bandpass_filter(x: np.ndarray, fs: float = 100.0, low: float = 1.0, high: float = 25.0) -> np.ndarray:
    """4th-order zero-phase Butterworth bandpass filter."""
    sos = signal.butter(4, [low, high], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def band_spectral_energy(seg: np.ndarray, fs: float = 100.0, f_lo: float = 2.0, f_hi: float = 25.0) -> float:
    """Welch PSD integral in [f_lo, f_hi] Hz."""
    freqs, psd = signal.welch(seg, fs=fs, window="hann", nperseg=min(len(seg), 100), noverlap=50)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    return float(np.trapezoid(psd[mask], freqs[mask])) if hasattr(np, "trapezoid") else float(np.trapz(psd[mask], freqs[mask]))


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Non-parametric Cliff's delta effect size using Mann-Whitney U."""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return 0.0
    u_stat, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
    return float((2.0 * u_stat) / (n1 * n2) - 1.0)


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    min_so_far = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = pvals[idx] * m / (rank_rev + 1)
        min_so_far = min(min_so_far, val)
        adj[idx] = min_so_far
    return adj.tolist()


def extract_windows_for_eda(subset_id: int) -> tuple[dict, pd.DataFrame, np.ndarray]:
    """Load subset, audit raw quality, and compute clean 2-s window descriptors."""
    sdir = DATA_DIR / f"PVS_{subset_id}"
    cols = [
        "timestamp",
        "acc_z_dashboard",
        "acc_z_above_suspension",
        "acc_z_below_suspension",
        "speed",
    ]
    df_mpu = pd.read_csv(sdir / "dataset_gps_mpu_left.csv", usecols=cols)
    df_lbl = pd.read_csv(sdir / "dataset_labels.csv")
    assert len(df_mpu) == len(df_lbl)

    dt = df_mpu["timestamp"].diff().dropna()
    fs_est = float(1.0 / dt.median())
    nan_count = int(df_mpu["acc_z_dashboard"].isna().sum() + df_mpu["speed"].isna().sum())
    speed_vals = df_mpu["speed"].dropna().to_numpy()
    standstill_samples = int((df_mpu["speed"] < MIN_SPEED_MS).sum())

    # Continuous bandpass across the clean (interpolated if any tiny NaN) stream
    az_raw = df_mpu["acc_z_dashboard"].to_numpy(dtype=float)
    if np.isnan(az_raw).any():
        az_raw = pd.Series(az_raw).interpolate(limit_direction="both").to_numpy()
    az_bp = bandpass_filter(az_raw, fs=FS_NOMINAL, low=1.0, high=25.0)

    n_total = len(df_mpu)
    n_win_raw = n_total // W_SAMPLES

    records = []
    flatline_wins = 0
    nan_wins = 0
    slow_wins = 0
    purities = []

    lbl_arr = df_lbl[["good_road_left", "regular_road_left", "bad_road_left",
                      "asphalt_road", "cobblestone_road", "dirt_road",
                      "speed_bump_asphalt", "speed_bump_cobblestone"]].to_numpy()

    for w_idx in range(n_win_raw):
        i0 = w_idx * W_SAMPLES
        i1 = i0 + W_SAMPLES
        seg_raw = df_mpu["acc_z_dashboard"].iloc[i0:i1].to_numpy(dtype=float)
        seg_spd = df_mpu["speed"].iloc[i0:i1].to_numpy(dtype=float)

        if np.isnan(seg_raw).any() or np.isnan(seg_spd).any():
            nan_wins += 1
            continue
        if np.std(seg_raw) < 1e-8:
            flatline_wins += 1
            continue
        mean_spd = float(np.mean(seg_spd))
        if mean_spd < MIN_SPEED_MS:
            slow_wins += 1
            continue

        seg_bp = az_bp[i0:i1]
        # Huber conditioning for robust spectral energy
        sig_w = max(madn(seg_bp), 1e-9)
        med_w = np.median(seg_bp)
        seg_huber = sig_w * huber_psi((seg_bp - med_w) / sig_w, c=2.5)

        e_bp = band_spectral_energy(seg_bp, fs=FS_NOMINAL, f_lo=2.0, f_hi=25.0)
        e_huber = band_spectral_energy(seg_huber, fs=FS_NOMINAL, f_lo=2.0, f_hi=25.0)
        rms_bp = float(np.sqrt(np.mean(seg_bp ** 2)))
        rms_raw = float(np.sqrt(np.mean((seg_raw - np.mean(seg_raw)) ** 2)))
        kurt_bp = float(stats.kurtosis(seg_bp, fisher=True))

        # Majority quality & surface label + purity
        w_lbl = lbl_arr[i0:i1]
        qual_votes = w_lbl[:, 0:3].mean(axis=0)  # good, regular, bad
        qual_idx = int(np.argmax(qual_votes))
        qual_name = ["good", "regular", "bad"][qual_idx]
        purities.append(float(qual_votes[qual_idx]))

        surf_votes = w_lbl[:, 3:6].mean(axis=0)  # asphalt, cobblestone, dirt
        surf_name = ["asphalt", "cobblestone", "dirt"][int(np.argmax(surf_votes))]

        has_bump = int((w_lbl[:, 6].sum() + w_lbl[:, 7].sum()) > 10)

        records.append({
            "subset": f"PVS_{subset_id}",
            "win_idx": w_idx,
            "t_mid": float(df_mpu["timestamp"].iloc[i0 + W_SAMPLES // 2] - df_mpu["timestamp"].iloc[0]),
            "speed_ms": mean_spd,
            "speed_kmh": mean_spd * 3.6,
            "rms_raw": rms_raw,
            "rms_bp": rms_bp,
            "e_bp": e_bp,
            "e_huber": e_huber,
            "kurt_bp": kurt_bp,
            "quality": qual_name,
            "surface": surf_name,
            "is_good": int(qual_name == "good"),
            "has_bump": has_bump,
        })

    win_df = pd.DataFrame(records)
    audit = {
        "subset": f"PVS_{subset_id}",
        "raw_samples": int(n_total),
        "est_fs_hz": round(fs_est, 3),
        "nan_samples": nan_count,
        "standstill_samples_lt_2ms": standstill_samples,
        "speed_kmh_p05": round(float(np.percentile(speed_vals, 5) * 3.6), 2),
        "speed_kmh_median": round(float(np.median(speed_vals) * 3.6), 2),
        "speed_kmh_p95": round(float(np.percentile(speed_vals, 95) * 3.6), 2),
        "speed_kmh_max": round(float(np.max(speed_vals) * 3.6), 2),
        "raw_windows": int(n_win_raw),
        "dropped_nan_wins": int(nan_wins),
        "dropped_flatline_wins": int(flatline_wins),
        "dropped_slow_wins": int(slow_wins),
        "valid_windows": int(len(win_df)),
        "retained_pct": round(100.0 * len(win_df) / max(n_win_raw, 1), 2),
        "mean_label_purity_pct": round(100.0 * float(np.mean(purities)), 2),
        "good_windows": int((win_df["quality"] == "good").sum()),
        "regular_windows": int((win_df["quality"] == "regular").sum()),
        "bad_windows": int((win_df["quality"] == "bad").sum()),
        "bump_windows": int((win_df["has_bump"] == 1).sum()),
    }
    return audit, win_df, az_bp


def compute_transmissibility_pvs1() -> dict:
    """Compute Welch PSD across below_suspension, above_suspension, and dashboard on PVS 1."""
    sdir = DATA_DIR / "PVS_1"
    cols = ["acc_z_below_suspension", "acc_z_above_suspension", "acc_z_dashboard", "speed"]
    df = pd.read_csv(sdir / "dataset_gps_mpu_left.csv", usecols=cols)
    moving = df["speed"].to_numpy() >= MIN_SPEED_MS

    psd_out = {}
    freqs_ref = None
    for col in ["acc_z_below_suspension", "acc_z_above_suspension", "acc_z_dashboard"]:
        sig = df[col].to_numpy(dtype=float)
        sig_bp = bandpass_filter(sig, fs=FS_NOMINAL, low=0.5, high=45.0)
        freqs, psd = signal.welch(sig_bp[moving], fs=FS_NOMINAL, window="hann", nperseg=512, noverlap=256)
        freqs_ref = freqs
        psd_out[col] = psd

    h_db_dash_vs_below = 10.0 * np.log10(
        (psd_out["acc_z_dashboard"] + 1e-12) / (psd_out["acc_z_below_suspension"] + 1e-12)
    )
    h_db_above_vs_below = 10.0 * np.log10(
        (psd_out["acc_z_above_suspension"] + 1e-12) / (psd_out["acc_z_below_suspension"] + 1e-12)
    )

    np.savez(
        RESULTS_DIR / "transmissibility_pvs1.npz",
        freqs=freqs_ref,
        psd_below=psd_out["acc_z_below_suspension"],
        psd_above=psd_out["acc_z_above_suspension"],
        psd_dash=psd_out["acc_z_dashboard"],
        h_db_dash_vs_below=h_db_dash_vs_below,
        h_db_above_vs_below=h_db_above_vs_below,
    )

    mask_low = (freqs_ref >= 1.0) & (freqs_ref <= 4.0)
    mask_high = (freqs_ref >= 10.0) & (freqs_ref <= 25.0)
    return {
        "mean_atten_db_1_4hz_dash_vs_below": round(float(np.mean(h_db_dash_vs_below[mask_low])), 2),
        "mean_atten_db_10_25hz_dash_vs_below": round(float(np.mean(h_db_dash_vs_below[mask_high])), 2),
        "mean_atten_db_10_25hz_above_vs_below": round(float(np.mean(h_db_above_vs_below[mask_high])), 2),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    audits = []
    all_wins = []
    az_bp_pvs1 = None

    for sid in SUBSETS:
        print(f"Processing PVS_{sid} for EDA & Physics...")
        audit, wdf, az_bp = extract_windows_for_eda(sid)
        audits.append(audit)
        all_wins.append(wdf)
        if sid == 1:
            az_bp_pvs1 = az_bp

    audit_df = pd.DataFrame(audits)
    audit_df.to_csv(RESULTS_DIR / "data_hygiene_audit.csv", index=False)
    with open(RESULTS_DIR / "data_hygiene_audit.json", "w", encoding="utf-8") as f:
        json.dump(audits, f, indent=2)

    df_all = pd.concat(all_wins, ignore_index=True)

    # 1. Normality tests on PVS_1 moving bandpassed acc_z_dashboard
    rng = np.random.default_rng(42)
    sub_5k = rng.choice(az_bp_pvs1, size=5000, replace=False)
    shapiro_w, shapiro_p = stats.shapiro(sub_5k)
    k2_stat, k2_p = stats.normaltest(az_bp_pvs1)
    normality = {
        "shapiro_W_5k": round(float(shapiro_w), 5),
        "shapiro_p": float(shapiro_p),
        "dagostino_K2_full": round(float(k2_stat), 2),
        "dagostino_p": float(k2_p),
        "skewness_full": round(float(stats.skew(az_bp_pvs1)), 4),
        "excess_kurtosis_full": round(float(stats.kurtosis(az_bp_pvs1, fisher=True)), 4),
    }

    # 2. ISO 8608 Speed-Vibration Scaling Law on smooth asphalt (good_road_left)
    good_all = df_all[df_all["quality"] == "good"].copy()
    good_pvs1 = good_all[good_all["subset"] == "PVS_1"].copy()

    log_v_all = np.log10(good_all["speed_ms"].to_numpy())
    log_e_all = np.log10(good_all["e_huber"].to_numpy() + 1e-12)
    slope_all, intercept_all, lo_all, hi_all = stats.theilslopes(log_e_all, log_v_all, 0.95)

    log_v_p1 = np.log10(good_pvs1["speed_ms"].to_numpy())
    log_e_p1 = np.log10(good_pvs1["e_huber"].to_numpy() + 1e-12)
    slope_p1, _, lo_p1, hi_p1 = stats.theilslopes(log_e_p1, log_v_p1, 0.95)

    # Use clean physics exponent derived from PVS_1 (rounded to nearest 0.5 for zero-overfit invariance)
    alpha_clean = float(np.round(slope_p1 * 2.0) / 2.0)
    rho_raw, p_rho_raw = stats.spearmanr(good_all["speed_ms"], good_all["e_huber"])
    e_norm_all = good_all["e_huber"] / (good_all["speed_ms"] ** alpha_clean)
    rho_norm, p_rho_norm = stats.spearmanr(good_all["speed_ms"], e_norm_all)

    # Also evaluate exact PVS_1 slope
    e_norm_exact = good_all["e_huber"] / (good_all["speed_ms"] ** slope_p1)
    rho_norm_exact, _ = stats.spearmanr(good_all["speed_ms"], e_norm_exact)

    speed_law = {
        "theil_sen_slope_pvs1": round(float(slope_p1), 4),
        "theil_sen_ci95_pvs1": [round(float(lo_p1), 4), round(float(hi_p1), 4)],
        "theil_sen_slope_all5": round(float(slope_all), 4),
        "theil_sen_ci95_all5": [round(float(lo_all), 4), round(float(hi_all), 4)],
        "alpha_selected": alpha_clean,
        "spearman_speed_vs_raw_energy_good": round(float(rho_raw), 4),
        "spearman_speed_vs_raw_p": float(p_rho_raw),
        "spearman_speed_vs_norm_energy_good": round(float(rho_norm), 4),
        "spearman_speed_vs_norm_p": float(p_rho_norm),
        "spearman_speed_vs_exact_norm": round(float(rho_norm_exact), 4),
    }

    # 3. Proposed RS-RQI raw index across all windows (log10(E_huber / v^alpha))
    df_all["rs_rqi_raw"] = np.log10((df_all["e_huber"] + 1e-12) / (df_all["speed_ms"] ** alpha_clean))

    # 4. Hypothesis testing across Road Quality classes (Good vs Regular vs Bad)
    g_vals = df_all.loc[df_all["quality"] == "good", "rs_rqi_raw"].to_numpy()
    r_vals = df_all.loc[df_all["quality"] == "regular", "rs_rqi_raw"].to_numpy()
    b_vals = df_all.loc[df_all["quality"] == "bad", "rs_rqi_raw"].to_numpy()

    kw_h, kw_p = stats.kruskal(g_vals, r_vals, b_vals)
    pairs = [("good", "regular", g_vals, r_vals), ("regular", "bad", r_vals, b_vals), ("good", "bad", g_vals, b_vals)]
    raw_pvals = []
    pair_stats = []
    for n1, n2, x1, x2 in pairs:
        u_stat, p_val = stats.mannwhitneyu(x1, x2, alternative="two-sided")
        delta = cliffs_delta(x2, x1)  # positive means second class has larger RS-RQI
        raw_pvals.append(float(p_val))
        pair_stats.append({
            "pair": f"{n1}_vs_{n2}",
            "u_stat": float(u_stat),
            "p_raw": float(p_val),
            "cliffs_delta": round(delta, 4),
        })

    fdr_pvals = benjamini_hochberg(raw_pvals)
    for i, item in enumerate(pair_stats):
        item["p_bonferroni"] = min(1.0, item["p_raw"] * len(pairs))
        item["p_bh_fdr"] = fdr_pvals[i]

    # Surface types Kruskal-Wallis (asphalt vs cobblestone vs dirt)
    a_vals = df_all.loc[df_all["surface"] == "asphalt", "rs_rqi_raw"].to_numpy()
    c_vals = df_all.loc[df_all["surface"] == "cobblestone", "rs_rqi_raw"].to_numpy()
    d_vals = df_all.loc[df_all["surface"] == "dirt", "rs_rqi_raw"].to_numpy()
    kw_surf_h, kw_surf_p = stats.kruskal(a_vals, c_vals, d_vals)

    # 5. Transmissibility on PVS 1
    transmissibility = compute_transmissibility_pvs1()

    summary = {
        "totals": {
            "total_raw_samples": int(audit_df["raw_samples"].sum()),
            "total_valid_windows": int(audit_df["valid_windows"].sum()),
            "total_good_windows": int(audit_df["good_windows"].sum()),
            "total_regular_windows": int(audit_df["regular_windows"].sum()),
            "total_bad_windows": int(audit_df["bad_windows"].sum()),
        },
        "normality_pvs1": normality,
        "speed_scaling_law": speed_law,
        "kruskal_quality": {"H": round(float(kw_h), 2), "p": float(kw_p)},
        "pairwise_quality": pair_stats,
        "kruskal_surface": {"H": round(float(kw_surf_h), 2), "p": float(kw_surf_p)},
        "quality_medians_rs_rqi": {
            "good": round(float(np.median(g_vals)), 4),
            "regular": round(float(np.median(r_vals)), 4),
            "bad": round(float(np.median(b_vals)), 4),
        },
        "transmissibility_pvs1": transmissibility,
    }

    with open(RESULTS_DIR / "eda_physics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    df_all.to_csv(RESULTS_DIR / "eda_windows_all.csv", index=False)
    print("\n=== Data Hygiene Audit ===")
    print(audit_df.to_string(index=False))
    print("\n=== Physics & Hypothesis Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
