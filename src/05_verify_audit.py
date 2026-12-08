"""Blind Out-of-Sample Generalization (PVS 5, 6, 8, 9) & PDF-to-Results Audit.

Downloads the 4 completely unseen PVS datasets (skipping MP4 videos), runs the
exact frozen RS-RQI pipeline (alpha=1.0, c=2.5, N_cal=40, Z=3.0) against all
4 classical baselines, and verifies all numbers in EE473_PVS_Presentation.tex
match results/*.json and results/*.csv.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
TEX_PATH = PROJECT_ROOT / "presentation" / "EE473_PVS_Presentation.tex"

UNSEEN_SUBSETS = [5, 6, 8, 9]
FILES = [
    "dataset_gps_mpu_left.csv",
    "dataset_labels.csv",
    "dataset_settings_left.csv",
]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dl = load_module("dl_mod", PROJECT_ROOT / "src" / "01_download_data.py")
bench = load_module("bench_mod", PROJECT_ROOT / "src" / "03_benchmark_and_robustness.py")


def audit_tex_numbers(eda_sum: dict, bench_res: dict) -> list[dict]:
    """Verify key numbers reported in the Beamer .tex match empirical JSONs."""
    tex = TEX_PATH.read_text(encoding="utf-8")
    avg_row = next(r for r in bench_res["main_comparison"] if r["Subset"] == "Average")

    expected_tokens = [
        ("total_raw_samples", f"{eda_sum['totals']['total_raw_samples']:,}"),
        ("total_valid_windows", f"{eda_sum['totals']['total_valid_windows']:,}"),
        ("shapiro_W_5k", f"{eda_sum['normality_pvs1']['shapiro_W_5k']:.4f}"),
        ("dagostino_K2_full", f"{eda_sum['normality_pvs1']['dagostino_K2_full']:.2f}"),
        ("excess_kurtosis_full", f"{eda_sum['normality_pvs1']['excess_kurtosis_full']:.3f}"),
        ("spearman_raw", f"{eda_sum['speed_scaling_law']['spearman_speed_vs_raw_energy_good']:.3f}"),
        ("spearman_norm", f"{eda_sum['speed_scaling_law']['spearman_speed_vs_norm_energy_good']:.3f}"),
        ("kruskal_H", f"{eda_sum['kruskal_quality']['H']:.1f}"),
        ("rs_rqi_avg_bacc", f"{avg_row['RS-RQI_BAcc']:.2f}"),
        ("rs_rqi_avg_f1", f"{avg_row['RS-RQI_F1']:.2f}"),
        ("rs_rqi_avg_far", f"{avg_row['RS-RQI_FAR']:.2f}"),
        ("rs_rqi_avg_auc", f"{avg_row['RS-RQI_AUC']:.2f}"),
        ("rms_avg_bacc", f"{avg_row['RMS-3s_BAcc']:.2f}"),
        ("stress_sigma20_rsrqi", f"{bench_res['stress_test_sigma']['bacc']['RS-RQI'][-1]:.2f}"),
        ("stress_pout20_rsrqi", f"{bench_res['stress_test_pout']['bacc']['RS-RQI'][-1]:.2f}"),
    ]

    checks = []
    for key, val_str in expected_tokens:
        found = val_str in tex
        checks.append({"metric": key, "expected": val_str, "found_in_tex": found})
    return checks


def main() -> None:
    print(f"Downloading & verifying unseen subsets {UNSEEN_SUBSETS}...")
    for sid in UNSEEN_SUBSETS:
        sdir = DATA_DIR / f"PVS_{sid}"
        for fname in FILES:
            status = dl.download_file(sid, fname, sdir / fname)
            print(f"  [PVS {sid}] {fname}: {status}")
        n_mpu, n_lbl, fs = dl.verify_alignment(sdir)
        print(f"  [PVS {sid}] aligned: {n_mpu:,} rows @ {fs:.2f} Hz")

    sos_bp = signal.butter(4, [1.0, 25.0], btype="bandpass", fs=bench.FS, output="sos")
    methods = ["Peak-Z", "RMS-3s", "BP-ZScore", "FFT-3s", "RS-RQI"]

    blind_rows = []
    for sid in UNSEEN_SUBSETS:
        d = bench.load_valid_windows(sid)
        feats = bench.extract_features_from_stream(d["az_full"], d["valid_idx"], d["speed_ms"], sos_bp)
        res, _, eval_mask = bench.evaluate_dataset(feats, d["y_degraded"])
        row = {
            "Subset": f"PVS_{sid}",
            "Valid_Wins": int(len(d["y_degraded"])),
            "HeldOut_Wins": int(eval_mask.sum()),
        }
        for m in methods:
            row[f"{m}_BAcc"] = res[m]["bacc"]
            row[f"{m}_F1"] = res[m]["f1"]
            row[f"{m}_FAR"] = res[m]["far"]
            row[f"{m}_AUC"] = res[m]["auc"]
        blind_rows.append(row)

    df_blind = pd.DataFrame(blind_rows)
    avg_row = {"Subset": "Blind_Avg", "Valid_Wins": int(df_blind["Valid_Wins"].sum()), "HeldOut_Wins": int(df_blind["HeldOut_Wins"].sum())}
    for col in df_blind.columns:
        if col not in ("Subset", "Valid_Wins", "HeldOut_Wins"):
            avg_row[col] = round(float(df_blind[col].mean()), 2)
    df_blind = pd.concat([df_blind, pd.DataFrame([avg_row])], ignore_index=True)
    df_blind.to_csv(RESULTS_DIR / "table_blind_unseen_pvs5689.csv", index=False)

    with open(RESULTS_DIR / "eda_physics_summary.json", encoding="utf-8") as f:
        eda_sum = json.load(f)
    with open(RESULTS_DIR / "benchmark_results.json", encoding="utf-8") as f:
        bench_res = json.load(f)

    tex_checks = audit_tex_numbers(eda_sum, bench_res)
    all_tex_ok = all(c["found_in_tex"] for c in tex_checks)
    blind_beats_all = all(
        avg_row["RS-RQI_BAcc"] > avg_row[f"{m}_BAcc"]
        for m in ["Peak-Z", "RMS-3s", "BP-ZScore", "FFT-3s"]
    )

    audit_report = {
        "unseen_subsets": UNSEEN_SUBSETS,
        "blind_results": df_blind.to_dict(orient="records"),
        "tex_consistency_checks": tex_checks,
        "ALL_TEX_NUMBERS_MATCH": all_tex_ok,
        "BLIND_RS_RQI_BEATS_ALL_BASELINES": blind_beats_all,
        "ALL_CHECKS_PASSED": bool(all_tex_ok and blind_beats_all),
    }
    with open(RESULTS_DIR / "verification_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    print("\n=== Blind Out-of-Sample Results (Unseen PVS 5, 6, 8, 9) ===")
    cols_show = ["Subset", "Valid_Wins", "Peak-Z_BAcc", "RMS-3s_BAcc", "BP-ZScore_BAcc", "FFT-3s_BAcc", "RS-RQI_BAcc", "RS-RQI_AUC", "RS-RQI_FAR"]
    print(df_blind[cols_show].to_string(index=False))
    print("\n=== TeX Number Audit ===")
    for c in tex_checks:
        print(f"  {c['metric']:<24} {c['expected']:<10} -> {'OK' if c['found_in_tex'] else 'MISSING!'}")
    print("\nALL_CHECKS_PASSED:", audit_report["ALL_CHECKS_PASSED"])


if __name__ == "__main__":
    main()
