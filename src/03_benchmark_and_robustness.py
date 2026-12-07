"""Zero-ML Detection Benchmark, Speed Stratification, and Outlier Stress Tests.

Compares 4 classical baselines (Peak-Z, RMS-3sigma, BP-ZScore, FFT-3sigma)
against the proposed Robust Speed-Normalized Spectral & M-Estimation Index
(RS-RQI) across PVS 1, 2, 3, 4, and 7 using zero ML libraries.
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

FS = 100.0
W_SAMPLES = 200  # 2-second non-overlapping windows
MIN_SPEED_MS = 2.0  # ~7.2 km/h
N_CAL = 40  # First 40 valid smooth-road windows (~80 s) for calibration
ALPHA_SPEED = 1.0  # Derived from PVS_1 Theil-Sen log-log slope in 02_eda_and_physics.py
HUBER_C = 2.5
Z_THRESH = 3.0
MC_TRIALS = 20


def madn_vec(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Normalized MAD along given axis."""
    med = np.median(x, axis=axis, keepdims=True)
    mad = np.median(np.abs(x - med), axis=axis)
    return 1.4826 * mad


def huber_condition_2d(x: np.ndarray, c: float = HUBER_C) -> np.ndarray:
    """Apply sample-level Huber M-estimation within each window (shape: n_win x W)."""
    med = np.median(x, axis=1, keepdims=True)
    sig = np.maximum(madn_vec(x, axis=1)[:, None], 1e-9)
    u = (x - med) / sig
    psi = np.where(np.abs(u) <= c, u, c * np.sign(u))
    return med + sig * psi


def roc_auc_mw(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact threshold-free ROC-AUC via Mann-Whitney U rank statistic (no sklearn)."""
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    u_stat, _ = stats.mannwhitneyu(pos, neg, alternative="greater")
    return float(u_stat / (len(pos) * len(neg)))


def eval_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict:
    """Compute Balanced Accuracy, F1, Precision, Recall, FAR, and ROC-AUC."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    far = fp / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
    bacc = 0.5 * (tpr + tnr)
    auc = roc_auc_mw(y_true, scores)
    return {
        "bacc": round(100.0 * bacc, 2),
        "f1": round(100.0 * f1, 2),
        "precision": round(100.0 * prec, 2),
        "recall": round(100.0 * tpr, 2),
        "far": round(100.0 * far, 2),
        "auc": round(100.0 * auc, 2),
    }


def load_valid_windows(subset_id: int) -> dict:
    """Load raw valid moving 2-s windows and metadata for one PVS subset."""
    sdir = DATA_DIR / f"PVS_{subset_id}"
    df_mpu = pd.read_csv(
        sdir / "dataset_gps_mpu_left.csv",
        usecols=["acc_z_dashboard", "speed"],
    )
    lbl_cols = [
        "good_road_left",
        "asphalt_road",
        "cobblestone_road",
        "dirt_road",
        "speed_bump_asphalt",
        "speed_bump_cobblestone",
    ]
    df_lbl = pd.read_csv(sdir / "dataset_labels.csv", usecols=lbl_cols)[lbl_cols]

    az = df_mpu["acc_z_dashboard"].to_numpy(dtype=float)
    spd = df_mpu["speed"].to_numpy(dtype=float)
    n_win = len(az) // W_SAMPLES

    valid_idx = []
    mean_spd = []
    is_good = []
    is_asphalt = []
    is_cobble = []
    has_bump = []

    lbl_arr = df_lbl.to_numpy()
    for w in range(n_win):
        i0 = w * W_SAMPLES
        i1 = i0 + W_SAMPLES
        seg = az[i0:i1]
        seg_s = spd[i0:i1]
        if np.isnan(seg).any() or np.isnan(seg_s).any() or np.std(seg) < 1e-8:
            continue
        ms = float(np.mean(seg_s))
        if ms < MIN_SPEED_MS:
            continue
        valid_idx.append(w)
        mean_spd.append(ms)
        w_lbl = lbl_arr[i0:i1]
        is_good.append(int(w_lbl[:, 0].mean() >= 0.5))
        is_asphalt.append(int(w_lbl[:, 1].mean() >= 0.5))
        is_cobble.append(int(w_lbl[:, 2].mean() >= 0.5))
        has_bump.append(int((w_lbl[:, 4].sum() + w_lbl[:, 5].sum()) > 10))

    raw_wins = np.stack([az[w * W_SAMPLES : (w + 1) * W_SAMPLES] for w in valid_idx], axis=0)
    return {
        "subset": f"PVS_{subset_id}",
        "az_full": az,
        "valid_idx": np.array(valid_idx, dtype=int),
        "raw_wins": raw_wins,  # shape: (n_valid, 200)
        "speed_ms": np.array(mean_spd, dtype=float),
        "y_degraded": 1 - np.array(is_good, dtype=int),  # 1 = non-good road, 0 = smooth asphalt
        "is_asphalt": np.array(is_asphalt, dtype=int),
        "is_cobble": np.array(is_cobble, dtype=int),
        "has_bump": np.array(has_bump, dtype=int),
    }


def extract_features_from_stream(
    az_stream: np.ndarray, valid_idx: np.ndarray, speed_ms: np.ndarray, sos_bp: np.ndarray
) -> dict[str, np.ndarray]:
    """Compute all 5 method features cleanly from raw (possibly corrupted) stream."""
    # Extract windows for time-domain baselines
    raw_wins = np.stack([az_stream[w * W_SAMPLES : (w + 1) * W_SAMPLES] for w in valid_idx], axis=0)
    raw_centered = raw_wins - np.mean(raw_wins, axis=1, keepdims=True)
    peak_z = np.max(np.abs(raw_centered), axis=1)
    rms_raw = np.sqrt(np.mean(raw_centered ** 2, axis=1))

    # Bandpass filter full stream (handles edge effects properly)
    az_bp = signal.sosfiltfilt(sos_bp, az_stream)
    bp_wins = np.stack([az_bp[w * W_SAMPLES : (w + 1) * W_SAMPLES] for w in valid_idx], axis=0)
    rms_bp = np.sqrt(np.mean(bp_wins ** 2, axis=1))

    # Classical FFT/Welch band energy (2-25 Hz)
    freqs, psd_bp = signal.welch(bp_wins, fs=FS, window="hann", nperseg=100, noverlap=50, axis=1)
    fmask = (freqs >= 2.0) & (freqs <= 25.0)
    trap_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    e_fft = trap_fn(psd_bp[:, fmask], freqs[fmask], axis=1)

    # Proposed RS-RQI: Huber conditioning + Welch PSD (2-25 Hz) + log10(E / v^alpha)
    bp_huber = huber_condition_2d(bp_wins, c=HUBER_C)
    _, psd_hub = signal.welch(bp_huber, fs=FS, window="hann", nperseg=100, noverlap=50, axis=1)
    e_hub = trap_fn(psd_hub[:, fmask], freqs[fmask], axis=1)
    rs_rqi = np.log10((e_hub + 1e-12) / (speed_ms ** ALPHA_SPEED))

    # Secondary diagnostics on clean/conditioned signal
    kurt_bp = stats.kurtosis(bp_wins, axis=1, fisher=True)
    crest_bp = np.max(np.abs(bp_wins), axis=1) / np.maximum(rms_bp, 1e-9)

    return {
        "Peak-Z": peak_z,
        "RMS-3s": rms_raw,
        "BP-ZScore": rms_bp,
        "FFT-3s": e_fft,
        "RS-RQI": rs_rqi,
        "_kurt": kurt_bp,
        "_crest": crest_bp,
    }


def evaluate_dataset(feats: dict[str, np.ndarray], y_degraded: np.ndarray) -> tuple[dict, dict, np.ndarray]:
    """Calibrate strictly on first N_CAL smooth windows and evaluate on held-out windows."""
    good_indices = np.where(y_degraded == 0)[0]
    cal_idx = good_indices[:N_CAL]
    eval_mask = np.ones(len(y_degraded), dtype=bool)
    eval_mask[cal_idx] = False

    y_eval = y_degraded[eval_mask]
    metrics_out = {}
    zscores_out = {}

    for mname in ["Peak-Z", "RMS-3s", "BP-ZScore", "FFT-3s"]:
        vals = feats[mname]
        cal_vals = vals[cal_idx]
        mu0 = float(np.mean(cal_vals))
        sd0 = max(float(np.std(cal_vals, ddof=1)), 1e-9)
        z = (vals - mu0) / sd0
        y_pred = (z[eval_mask] > Z_THRESH).astype(int)
        metrics_out[mname] = eval_binary_metrics(y_eval, y_pred, z[eval_mask])
        zscores_out[mname] = z

    # Proposed RS-RQI uses Median + MADN calibration
    vals_r = feats["RS-RQI"]
    cal_r = vals_r[cal_idx]
    med0 = float(np.median(cal_r))
    mad0 = max(float(madn_vec(cal_r, axis=0)), 1e-9)
    z_r = (vals_r - med0) / mad0
    y_pred_r = (z_r[eval_mask] > Z_THRESH).astype(int)
    metrics_out["RS-RQI"] = eval_binary_metrics(y_eval, y_pred_r, z_r[eval_mask])
    zscores_out["RS-RQI"] = z_r

    return metrics_out, zscores_out, eval_mask


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sos_bp = signal.butter(4, [1.0, 25.0], btype="bandpass", fs=FS, output="sos")
    methods = ["Peak-Z", "RMS-3s", "BP-ZScore", "FFT-3s", "RS-RQI"]

    datasets = {sid: load_valid_windows(sid) for sid in SUBSETS}

    # 1. Clean Benchmark across all 5 datasets
    main_table = []
    clean_cache = {}
    speed_eval_rows = []
    bump_rows = []

    for sid, d in datasets.items():
        feats = extract_features_from_stream(d["az_full"], d["valid_idx"], d["speed_ms"], sos_bp)
        res, zscores, eval_mask = evaluate_dataset(feats, d["y_degraded"])
        clean_cache[sid] = (feats, zscores, eval_mask)

        row = {"Subset": d["subset"]}
        for m in methods:
            row[f"{m}_BAcc"] = res[m]["bacc"]
            row[f"{m}_F1"] = res[m]["f1"]
            row[f"{m}_FAR"] = res[m]["far"]
            row[f"{m}_AUC"] = res[m]["auc"]
        main_table.append(row)

        # Collect speed-stratified evaluation rows
        spd_eval = d["speed_ms"][eval_mask] * 3.6
        y_eval = d["y_degraded"][eval_mask]
        for idx_local in range(len(y_eval)):
            s_kmh = spd_eval[idx_local]
            sbin = "Low (7-30)" if s_kmh < 30.0 else ("Med (30-50)" if s_kmh < 50.0 else "High (>50)")
            entry = {"subset": d["subset"], "speed_bin": sbin, "y_true": int(y_eval[idx_local])}
            for m in methods:
                entry[m] = int(zscores[m][eval_mask][idx_local] > Z_THRESH)
            speed_eval_rows.append(entry)

        # Collect localized bump vs smooth vs cobblestone rows
        for k in range(len(d["y_degraded"])):
            if d["has_bump"][k] == 1 and d["is_asphalt"][k] == 1:
                cat = "Speed Bump"
            elif d["y_degraded"][k] == 0 and d["is_asphalt"][k] == 1:
                cat = "Smooth Asphalt"
            elif d["is_cobble"][k] == 1 and d["has_bump"][k] == 0:
                cat = "Cobblestone"
            else:
                continue
            bump_rows.append({
                "subset": d["subset"],
                "category": cat,
                "rs_rqi": float(feats["RS-RQI"][k]),
                "kurtosis": float(feats["_kurt"][k]),
                "crest": float(feats["_crest"][k]),
            })

    df_main = pd.DataFrame(main_table)
    avg_row = {"Subset": "Average"}
    for col in df_main.columns:
        if col != "Subset":
            avg_row[col] = round(float(df_main[col].mean()), 2)
    df_main = pd.concat([df_main, pd.DataFrame([avg_row])], ignore_index=True)
    df_main.to_csv(RESULTS_DIR / "table_main_comparison.csv", index=False)

    print("\n=== Clean 5-Dataset Comparison (Balanced Accuracy % | F1 % | FAR %) ===")
    summary_cols = ["Subset"] + [f"{m}_BAcc" for m in methods] + [f"{m}_F1" for m in methods] + [f"{m}_FAR" for m in methods]
    print(df_main[summary_cols].to_string(index=False))

    # 2. Speed-Stratified Breakdown across all 5 datasets combined
    df_spd = pd.DataFrame(speed_eval_rows)
    speed_strat = {}
    for sbin in ["Low (7-30)", "Med (30-50)", "High (>50)"]:
        sub = df_spd[df_spd["speed_bin"] == sbin]
        yt = sub["y_true"].to_numpy()
        n_g = int((yt == 0).sum())
        n_d = int((yt == 1).sum())
        speed_strat[sbin] = {"n_total": int(len(sub)), "n_good": n_g, "n_deg": n_d}
        for m in methods:
            yp = sub[m].to_numpy()
            tp = int(np.sum((yt == 1) & (yp == 1)))
            tn = int(np.sum((yt == 0) & (yp == 0)))
            fp = int(np.sum((yt == 0) & (yp == 1)))
            fn = int(np.sum((yt == 1) & (yp == 0)))
            tpr = round(100.0 * tp / max(tp + fn, 1), 2) if n_d > 0 else None
            tnr = round(100.0 * tn / max(tn + fp, 1), 2) if n_g > 0 else None
            far = round(100.0 * fp / max(tn + fp, 1), 2) if n_g > 0 else None
            bacc = round(0.5 * (tpr + tnr), 2) if (tpr is not None and tnr is not None) else None
            speed_strat[sbin][m] = {
                "recall_deg": tpr,
                "specificity_good": tnr,
                "far": far,
                "bacc": bacc,
            }

    # 3. Secondary Bump vs Smooth vs Cobblestone Kurtosis analysis
    df_bump = pd.DataFrame(bump_rows)
    df_bump.to_csv(RESULTS_DIR / "bump_vs_rough_windows.csv", index=False)
    bump_summary = {}
    for cat in ["Smooth Asphalt", "Cobblestone", "Speed Bump"]:
        sub = df_bump[df_bump["category"] == cat]
        bump_summary[cat] = {
            "n": int(len(sub)),
            "kurtosis_median": round(float(sub["kurtosis"].median()), 3),
            "kurtosis_iqr": round(float(sub["kurtosis"].quantile(0.75) - sub["kurtosis"].quantile(0.25)), 3),
            "rs_rqi_median": round(float(sub["rs_rqi"].median()), 3),
        }
    u_bump, p_bump = stats.mannwhitneyu(
        df_bump.loc[df_bump["category"] == "Speed Bump", "kurtosis"],
        df_bump.loc[df_bump["category"] == "Cobblestone", "kurtosis"],
        alternative="greater",
    )
    bump_summary["mannwhitney_bump_gt_cobble_kurtosis_p"] = float(p_bump)

    # 4. Robustness Stress Test A: Increasing Outlier Amplitude sigma (p_out = 5%)
    rng = np.random.default_rng(2026)
    sigma_grid = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0]
    stress_sigma = {m: [] for m in methods}
    stress_sigma_f1 = {m: [] for m in methods}

    print("\nRunning Stress Test A (Outlier amplitude sigma, 20 MC trials each)...")
    for sig_amp in sigma_grid:
        trial_bacc = {m: [] for m in methods}
        trial_f1 = {m: [] for m in methods}
        n_trials = 1 if sig_amp == 0.0 else MC_TRIALS
        for _ in range(n_trials):
            ds_baccs = {m: [] for m in methods}
            ds_f1s = {m: [] for m in methods}
            for sid, d in datasets.items():
                az_corrupt = d["az_full"].copy()
                if sig_amp > 0.0:
                    mask_out = rng.random(len(az_corrupt)) < 0.05
                    n_out = int(mask_out.sum())
                    signs = rng.choice([-1.0, 1.0], size=n_out)
                    az_corrupt[mask_out] += sig_amp * signs * rng.uniform(0.5, 1.0, size=n_out)
                feats_c = extract_features_from_stream(az_corrupt, d["valid_idx"], d["speed_ms"], sos_bp)
                res_c, _, _ = evaluate_dataset(feats_c, d["y_degraded"])
                for m in methods:
                    ds_baccs[m].append(res_c[m]["bacc"])
                    ds_f1s[m].append(res_c[m]["f1"])
            for m in methods:
                trial_bacc[m].append(float(np.mean(ds_baccs[m])))
                trial_f1[m].append(float(np.mean(ds_f1s[m])))
        for m in methods:
            stress_sigma[m].append(round(float(np.mean(trial_bacc[m])), 2))
            stress_sigma_f1[m].append(round(float(np.mean(trial_f1[m])), 2))

    # 5. Robustness Stress Test B: Increasing Contamination Rate p_out (sigma = 12 m/s^2)
    pout_grid = [0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
    stress_pout = {m: [] for m in methods}

    print("Running Stress Test B (Contamination rate p_out, 20 MC trials each)...")
    for p_out in pout_grid:
        trial_bacc = {m: [] for m in methods}
        n_trials = 1 if p_out == 0.0 else MC_TRIALS
        for _ in range(n_trials):
            ds_baccs = {m: [] for m in methods}
            for sid, d in datasets.items():
                az_corrupt = d["az_full"].copy()
                if p_out > 0.0:
                    mask_out = rng.random(len(az_corrupt)) < p_out
                    n_out = int(mask_out.sum())
                    signs = rng.choice([-1.0, 1.0], size=n_out)
                    az_corrupt[mask_out] += 12.0 * signs * rng.uniform(0.5, 1.0, size=n_out)
                feats_c = extract_features_from_stream(az_corrupt, d["valid_idx"], d["speed_ms"], sos_bp)
                res_c, _, _ = evaluate_dataset(feats_c, d["y_degraded"])
                for m in methods:
                    ds_baccs[m].append(res_c[m]["bacc"])
            for m in methods:
                trial_bacc[m].append(float(np.mean(ds_baccs[m])))
        for m in methods:
            stress_pout[m].append(round(float(np.mean(trial_bacc[m])), 2))

    # 6. Save clean vs corrupted timeline sample on PVS_1 for visual proof figure (fig07)
    d1 = datasets[1]
    _, z_clean_1, _ = clean_cache[1]
    az_c1 = d1["az_full"].copy()
    mask_demo = rng.random(len(az_c1)) < 0.05
    n_demo = int(mask_demo.sum())
    az_c1[mask_demo] += 12.0 * rng.choice([-1.0, 1.0], size=n_demo) * rng.uniform(0.5, 1.0, size=n_demo)
    feats_c1 = extract_features_from_stream(az_c1, d1["valid_idx"], d1["speed_ms"], sos_bp)
    _, z_corr_1, _ = evaluate_dataset(feats_c1, d1["y_degraded"])

    pd.DataFrame({
        "win_order": np.arange(len(d1["y_degraded"])),
        "y_degraded": d1["y_degraded"],
        "speed_kmh": d1["speed_ms"] * 3.6,
        "z_rms_clean": z_clean_1["RMS-3s"],
        "z_rms_corrupt": z_corr_1["RMS-3s"],
        "z_rsrqi_clean": z_clean_1["RS-RQI"],
        "z_rsrqi_corrupt": z_corr_1["RS-RQI"],
    }).to_csv(RESULTS_DIR / "pvs1_visual_proof_timeline.csv", index=False)

    full_results = {
        "protocol": {
            "n_cal": N_CAL,
            "z_thresh": Z_THRESH,
            "alpha_speed": ALPHA_SPEED,
            "huber_c": HUBER_C,
            "mc_trials": MC_TRIALS,
        },
        "main_comparison": df_main.to_dict(orient="records"),
        "speed_stratified": speed_strat,
        "bump_vs_rough": bump_summary,
        "stress_test_sigma": {"sigma_grid": sigma_grid, "bacc": stress_sigma, "f1": stress_sigma_f1},
        "stress_test_pout": {"pout_grid": pout_grid, "bacc": stress_pout},
    }

    with open(RESULTS_DIR / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2)

    print("\n=== Speed-Stratified Summary ===")
    print(json.dumps(speed_strat, indent=2))
    print("\n=== Bump vs Rough Kurtosis ===")
    print(json.dumps(bump_summary, indent=2))
    print("\n=== Stress Test A (BAcc vs Sigma) ===")
    print(pd.DataFrame({"sigma": sigma_grid, **stress_sigma}).to_string(index=False))
    print("\n=== Stress Test B (BAcc vs p_out) ===")
    print(pd.DataFrame({"p_out": pout_grid, **stress_pout}).to_string(index=False))


if __name__ == "__main__":
    main()
