# EE 473 Data Science Project — Robust Road Quality & Anomaly Detection (PVS)

**Course:** EE 473 Data Science for Engineering Applications (IZTECH)  
**Approach:** 100% Machine-Learning-Free (Pure Data Science, Signal Processing, & Robust M-Estimation)  
**Dataset:** [PVS — Passive Vehicular Sensors Datasets](https://www.kaggle.com/datasets/jefmenegazzo/pvs-passive-vehicular-sensors-datasets) (`PVS 1, 2, 3, 4, 7` — 635,576 samples at 100 Hz)

---

## 1. Project Structure

```text
EE473-PVS-Yol-Analizi/
├── data/                                 # Git-ignored selective CSV downloads (PVS 1,2,3,4,7)
├── src/
│   ├── 01_download_data.py               # Selective CSV downloader (skips ~44 GB MP4 videos)
│   ├── 02_eda_and_physics.py             # Data hygiene, normality tests, ISO 8608 scaling, Welch PSD, KW/MW tests
│   ├── 03_benchmark_and_robustness.py    # Zero-ML 5-dataset benchmark + 20-trial Monte Carlo outlier stress tests
│   ├── 04_generate_figures.py            # Generates 8 publication-grade 300 DPI figures
│   └── 05_verify_audit.py                # Blind generalization test (PVS 5,6,8,9) & TeX-to-JSON consistency audit
├── tests/
│   └── test_rs_rqi.py                    # Mathematical invariants, zero-leakage, & zero-ML AST unit tests
├── results/
│   ├── data_hygiene_audit.csv / .json
│   ├── eda_physics_summary.json
│   ├── benchmark_results.json
│   ├── table_main_comparison.csv
│   ├── table_blind_unseen_pvs5689.csv
│   └── verification_audit.json
└── presentation/
    ├── figures/                          # 8 PNG plots included in Beamer deck
    ├── EE473_PVS_Presentation.tex        # TU Darmstadt SPG style Beamer source
    └── EE473_PVS_Presentation.pdf        # Compiled 21-slide presentation PDF
```

---

## 2. Reproducibility

```powershell
python src/01_download_data.py
python src/02_eda_and_physics.py
python src/03_benchmark_and_robustness.py
python src/04_generate_figures.py
python -m unittest discover -s tests -v
python src/05_verify_audit.py

cd presentation
pdflatex -interaction=nonstopmode EE473_PVS_Presentation.tex
pdflatex -interaction=nonstopmode EE473_PVS_Presentation.tex
```

---

## 3. Verified Empirical Findings (Zero ML, Zero Data Leakage)

* **Data Hygiene & Non-Gaussianity:** Across 5 sub-datasets (`635,576` raw samples, `2,908` valid moving 2-s windows with $v \ge 2.0\,\mathrm{m/s}$), Shapiro-Wilk ($W = 0.9589$, $p = 2.07\times 10^{-35}$) and D'Agostino-Pearson ($K^2 = 8749.13$, Excess Kurtosis $= 2.543$) prove heavy-tailed non-Gaussian behavior.
* **ISO 8608 Speed Scaling Law:** Robust Theil-Sen log-log regression on smooth asphalt gives $\alpha = 1.0$. Speed normalization reduces smooth-road Spearman correlation $\rho_s$ from `0.453` ($p = 1.05\times 10^{-56}$) to `0.074` (**83.6% bias reduction**).
* **Non-Parametric Separation:** Kruskal-Wallis $H = 2057.87$ ($p < 10^{-300}$); Mann-Whitney + BH-FDR gives Cliff's $\delta = 0.9869$ (Good vs. Regular) and $\delta = 0.9995$ (Good vs. Bad).
* **5-Dataset Benchmark (`N_cal = 40` smooth windows, threshold $Z = 3.0$):**

| Dataset | Peak-Z | RMS-3$\sigma$ | BP-ZScore | FFT-3$\sigma$ | **RS-RQI (Proposed)** | **RS-RQI AUC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `PVS_1` | 84.68% | 89.55% | 80.40% | 86.94% | **98.95%** | **99.94%** |
| `PVS_2` | 79.29% | 89.38% | 86.12% | 81.31% | **97.24%** | **99.61%** |
| `PVS_3` | 82.41% | 84.57% | 74.91% | 84.08% | **98.51%** | **99.48%** |
| `PVS_4` | 80.50% | 89.25% | 84.12% | 91.12% | **99.50%** | **99.47%** |
| `PVS_7` | 87.83% | 88.22% | 85.86% | 86.55% | **98.69%** | **99.50%** |
| **Average** | **82.94%** | **88.19%** | **82.28%** | **86.00%** | **98.58%** | **99.60%** |

* **Speed Stratification:** Low-speed (`7–30 km/h`) degraded-road recall improves from `61.2%–73.7%` (classical baselines) to **`97.3%`**, while high-speed (`>50 km/h`) smooth specificity remains **`100.0%`**.
* **Localized Impulses:** Excess Kurtosis separates localized speed bumps (median `+0.882`) from continuous cobblestone (`-0.058`, Mann-Whitney $p = 1.67\times 10^{-9}$).
* **Outlier Stress Tests (20 Monte Carlo trials):** Under $\sigma = 20\,\mathrm{m/s^2}$ impulsive spikes ($p_{\mathrm{out}} = 5\%$), all 4 baselines collapse to `52.1%–54.6%`, while **RS-RQI preserves `86.06%`** (+31.5 pp).
* **Blind Out-of-Sample Validation (`PVS 5, 6, 8, 9`):** On `445,329` completely unseen samples (`2,053` windows) with frozen parameters ($\alpha=1.0, c=2.5, Z=3.0$), **RS-RQI** achieves **`97.89%`** average Balanced Accuracy (`99.62%` ROC-AUC) vs. `89.18%` (`RMS-3σ`), `87.14%` (`FFT-3σ`), `86.52%` (`BP-ZScore`), and `78.17%` (`Peak-Z`).
* **Real-Time MCU Feasibility:** Measured Python runtime on `PVS_1` is **`0.0394 ms`** per 2-s window (`50,729x` faster than real-time). Theoretical embedded footprint is **~23,550 FLOPs** and **`< 4 KB` RAM** per 2-s window (`~1.1 ms` / `0.06%` CPU load on a `170 MHz` Cortex-M4F MCU such as `STM32G474`).

---

## 4. 3-Person Team Presentation Split Guide

1. **Member 1 (Slides 1–8) — Motivation & Physics EDA:**
   * Real-world motivation, why zero-ML & in-cabin-only sensing matters, data wrangling audit table, Shapiro-Wilk/D'Agostino normality rejection, ISO 8608 speed scaling ($\alpha=1.0$), and suspension transmissibility ($-13.7\,\mathrm{dB}$ high-freq isolation).
2. **Member 2 (Slides 9–12) — Preliminaries & Proposed `RS-RQI` Method:**
   * Why the 4 classical baselines (`Peak-Z`, `RMS-3σ`, `BP-ZScore`, `FFT-3σ`) fail (0% breakdown point, skewness, speed blindness), 3-stage `RS-RQI` pipeline, $\mathrm{madn}(\mathbf{x}) = 1.4826\cdot\mathrm{med}|\mathbf{x}-\mathrm{med}(\mathbf{x})|$, Huber $\psi_c$ ($c=2.5$), Welch PSD normalization, and `MADN` decision rule.
3. **Member 3 (Slides 13–20) — Experimental Results & Conclusion:**
   * Kruskal-Wallis & Mann-Whitney BH-FDR results, 5-dataset comparison table (`98.58%` BAcc / `99.60%` AUC), speed-stratified + speed-bump kurtosis results, Monte Carlo outlier stress tests (`fig06`), clean-vs-corrupted visual proof (`fig07`), and conclusions.

### Likely Q&A Prep (Dr.-Ing. Aylin Taştan)
* **Q: Why Huber ($c=2.5$) instead of median filtering or Tukey's biweight?**  
  *A: Median filtering is a nonlinear time-domain operation that distorts spectral frequency content; Huber $\psi_c$ preserves 98.8% Gaussian efficiency on clean samples while linearly bounding extreme MEMS spikes before Welch PSD estimation.*
* **Q: Did you tune $\alpha = 1.0$ or $Z = 3.0$ on test data?**  
  *A: No. $\alpha$ was derived solely from smooth-road `PVS_1` Theil-Sen slope (`0.91`, rounded to clean physics value `1.0`), and $Z=3.0$ is the standard $3\sigma$-equivalent threshold; threshold-free ROC-AUC (`99.60%`) confirms separation independent of threshold choice.*
* **Q: Why use the dataset labels if there is no ML?**  
  *A: Only the first 40 smooth-road windows (~80 s) are used for unsupervised baseline scale/location calibration; ground-truth labels on the remaining windows are used strictly for quantitative evaluation and non-parametric hypothesis testing.*
