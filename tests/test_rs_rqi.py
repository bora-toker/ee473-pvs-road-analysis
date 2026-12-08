"""Mathematical invariants, zero-leakage, and zero-ML AST unit tests for RS-RQI."""

from __future__ import annotations

import ast
import importlib.util
import unittest
from pathlib import Path

import numpy as np
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bench = load_module("bench_mod", SRC_DIR / "03_benchmark_and_robustness.py")
eda = load_module("eda_mod", SRC_DIR / "02_eda_and_physics.py")


class TestRSRQIInvariants(unittest.TestCase):
    def test_madn_gaussian_consistency(self) -> None:
        rng = np.random.default_rng(123)
        x = rng.normal(0.0, 2.5, size=100_000)
        est = float(bench.madn_vec(x, axis=0))
        self.assertAlmostEqual(est, 2.5, delta=0.05)

    def test_madn_breakdown_resilience_40pct(self) -> None:
        rng = np.random.default_rng(456)
        x = rng.normal(0.0, 1.0, size=(1, 1000))
        x[0, :400] = 1e5  # 40% extreme outliers (< 50% breakdown point)
        est_madn = float(bench.madn_vec(x, axis=1)[0])
        est_std = float(np.std(x))
        self.assertLess(est_madn, 3.0)
        self.assertGreater(est_std, 1e4)

    def test_huber_psi_exactness(self) -> None:
        rng = np.random.default_rng(789)
        w = rng.normal(0.0, 1.0, size=(1, 200))
        w[0, 0] = 50.0
        w[0, 1] = -50.0
        med = float(np.median(w))
        sig = float(bench.madn_vec(w, axis=1)[0])
        out = bench.huber_condition_2d(w, c=2.5)[0]
        # Extreme spikes clipped exactly to med +/- 2.5 * sig
        self.assertAlmostEqual(out[0], med + 2.5 * sig, places=6)
        self.assertAlmostEqual(out[1], med - 2.5 * sig, places=6)
        # Clean interior sample untouched
        interior_idx = int(np.argmin(np.abs(w[0] - med)))
        self.assertAlmostEqual(out[interior_idx], w[0, interior_idx], places=6)

    def test_parseval_welch_psd_conservation(self) -> None:
        rng = np.random.default_rng(101)
        fs = 100.0
        x = rng.normal(0.0, 1.7, size=4000)
        freqs, psd = signal.welch(x, fs=fs, window="hann", nperseg=200, noverlap=100)
        trap_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        total_power = float(trap_fn(psd, freqs))
        time_var = float(np.var(x))
        self.assertAlmostEqual(total_power, time_var, delta=0.15 * time_var)

    def test_zero_leakage_calibration_disjoint(self) -> None:
        rng = np.random.default_rng(202)
        n_win = 120
        y_deg = np.array([0] * 60 + [1] * 60)
        feats = {
            "Peak-Z": rng.normal(1.0, 0.1, size=n_win),
            "RMS-3s": rng.normal(1.0, 0.1, size=n_win),
            "BP-ZScore": rng.normal(1.0, 0.1, size=n_win),
            "FFT-3s": rng.normal(1.0, 0.1, size=n_win),
            "RS-RQI": np.concatenate([rng.normal(-1.8, 0.2, 60), rng.normal(-0.5, 0.2, 60)]),
        }
        metrics, _, eval_mask = bench.evaluate_dataset(feats, y_deg)
        # First N_CAL=40 smooth windows must be excluded from eval_mask
        self.assertEqual(int(eval_mask.sum()), n_win - bench.N_CAL)
        self.assertFalse(eval_mask[: bench.N_CAL].any())
        self.assertTrue(eval_mask[bench.N_CAL :].all())
        self.assertGreater(metrics["RS-RQI"]["bacc"], 95.0)

    def test_zero_ml_imports_in_src(self) -> None:
        forbidden = {"sklearn", "scikit_learn", "torch", "tensorflow", "keras", "xgboost", "lightgbm", "catboost"}
        for py_file in sorted(SRC_DIR.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_pkg = alias.name.split(".")[0].lower()
                        self.assertNotIn(root_pkg, forbidden, f"ML import {root_pkg} found in {py_file.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root_pkg = node.module.split(".")[0].lower()
                    self.assertNotIn(root_pkg, forbidden, f"ML import {root_pkg} found in {py_file.name}")


if __name__ == "__main__":
    unittest.main()
