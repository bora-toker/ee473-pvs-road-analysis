# Robust Road Quality & Anomaly Detection from Passive In-Cabin Vehicular Sensors

**Course:** EE 473 Data Science for Engineering Applications — Izmir Institute of Technology (IZTECH)  
**Instructor:** Dr.-Ing. Aylin Taştan  
**Team:** Bora Toker, Efran Efe Akbuga, Berfin Canbolant  
**Approach:** 100% Machine-Learning-Free (Pure Data Science, Spectral Signal Processing & Robust M-Estimation)  
**Dataset:** [PVS — Passive Vehicular Sensors Datasets](https://www.kaggle.com/datasets/jefmenegazzo/pvs-passive-vehicular-sensors-datasets) (all 9 subsets: `PVS 1–9`, **1,080,905** total samples at 100 Hz)

---

## Overview

Dedicated road profilometers (laser/LiDAR) and wheel-hub sensors cost thousands of dollars per vehicle, while deep-learning road classifiers (CNN/LSTM) act as GPU-dependent black boxes that degrade when vehicles or suspensions change.

This project introduces **RS-RQI (Robust Spectral Road Quality Index)** — a deterministic, closed-form, zero-ML pipeline using **only** in-cabin dashboard vertical acceleration (`a_z`) and GPS speed (`v`):

1. **Conditioning & Huber M-Estimation:** 4th-order zero-phase Butterworth bandpass (`1–25 Hz`) → window-level normalized MAD scale (`madn`, 50% breakdown point) → Huber score clipping (`c = 2.5`, 98.8% Gaussian efficiency).
2. **Speed-Normalized Spectral Energy:** Welch PSD integral over `[2, 25] Hz` → ISO 8608 speed normalization (`E_Huber / v^1.0`, derived via robust Theil-Sen regression) → `log10` symmetrization.
3. **Robust Calibration & Decision:** `N_cal = 40` initial smooth-road windows (`~80 s`) calibrated via `median` and `madn` → `Z_R > 3.0` flags degraded road surfaces, while **Excess Kurtosis** separates localized shocks (speed bumps) from continuous roughness (cobblestone/dirt).

---

## Project Structure

```text
ee473-pvs-road-analysis/
├── data/                                 # Git-ignored selective CSV downloads (PVS 1–9)
├── src/
│   ├── 01_download_data.py               # Selective Kaggle CSV downloader (skips ~44 GB MP4 videos)
│   ├── 02_eda_and_physics.py             # Data hygiene, normality tests, ISO 8608 scaling, Welch PSD, KW/MW tests
│   ├── 03_benchmark_and_robustness.py    # Zero-ML 5-dataset benchmark + 20-trial Monte Carlo outlier stress tests
│   ├── 04_generate_figures.py            # Generates 8 publication-grade 300 DPI figures
│   └── 05_verify_audit.py                # Blind validation (PVS 5,6,8,9) & TeX-to-JSON consistency audit
├── tests/
│   └── test_rs_rqi.py                    # Mathematical invariants, zero-leakage & zero-ML AST unit tests (6/6 pass)
├── results/
│   ├── data_hygiene_audit.csv / .json
│   ├── eda_physics_summary.json
│   ├── benchmark_results.json
│   ├── table_main_comparison.csv
│   ├── table_blind_unseen_pvs5689.csv
│   └── verification_audit.json
└── presentation/
    ├── figures/                          # 8 PNG plots included in Beamer deck
    ├── EE473_PVS_Presentation.tex        # IZTECH minimalist Beamer source (Crimson / Graphite / Teal)
    └── EE473_PVS_Presentation.pdf        # Compiled 22-slide presentation PDF
```

---

## Reproducibility

```powershell
# 1. Data download, analysis, benchmark, and figures
python src/01_download_data.py
python src/02_eda_and_physics.py
python src/03_benchmark_and_robustness.py
python src/04_generate_figures.py

# 2. Unit tests (includes AST scan guaranteeing zero ML imports)
python -m unittest discover -s tests -v

# 3. Blind out-of-sample validation (PVS 5,6,8,9) & TeX-to-JSON number audit
python src/05_verify_audit.py

# 4. Compile presentation (run twice for references/progress bar)
cd presentation
pdflatex -interaction=nonstopmode EE473_PVS_Presentation.tex
pdflatex -interaction=nonstopmode EE473_PVS_Presentation.tex
```

---

## Verified Empirical Findings (Zero ML, Zero Data Leakage)

* **Data Hygiene & Non-Gaussianity:** Across the 5 main sub-datasets (`PVS 1,2,3,4,7`: `635,576` raw samples, `2,908` valid moving 2-s windows with $v \ge 2.0\,\mathrm{m/s}$, `96.99%` label purity), Shapiro-Wilk ($W = 0.9589$, $p = 2.07\times 10^{-35}$) and D'Agostino-Pearson ($K^2 = 8749.13$, Excess Kurtosis $= 2.543$) confirm heavy-tailed non-Gaussian behavior.
* **ISO 8608 Speed Scaling Law:** Robust Theil-Sen log-log regression on smooth asphalt yields $\alpha = 0.91$ on `PVS_1` (`1.16` across all 5 → fixed physics exponent $\alpha = 1.0$). Speed normalization drops smooth-road Spearman correlation $\rho_s$ from `0.453` ($p = 1.05\times 10^{-56}$) to `0.074` (**83.6% bias reduction**).
* **Suspension Transmissibility (`PVS_1`):** Body resonance passes around `1–4 Hz` (mean attenuation `-3.51 dB`) while high-frequency road harshness (`10–25 Hz`) is attenuated by **`-13.72 dB`**, justifying full `[2, 25] Hz` Welch band integration.
* **Non-Parametric Separation:** Kruskal-Wallis $H = 2057.87$ ($p < 10^{-300}$); pairwise Mann-Whitney U + BH-FDR gives Cliff's $\delta = 0.9869$ (Good vs. Regular), $\delta = 0.3452$ (Regular vs. Bad), and $\delta = 0.9995$ (Good vs. Bad).

### Main 5-Dataset Benchmark (`N_cal = 40`, $Z = 3.0$)

| Dataset | Peak-Z | RMS-3$\sigma$ | BP-ZScore | FFT-3$\sigma$ | **RS-RQI (Proposed)** | **RS-RQI AUC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `PVS_1` (635 wins) | 84.68% | 89.55% | 80.40% | 86.94% | **98.95%** | **99.94%** |
| `PVS_2` (591 wins) | 79.29% | 89.38% | 86.12% | 81.31% | **97.24%** | **99.61%** |
| `PVS_3` (472 wins) | 82.41% | 84.57% | 74.91% | 84.08% | **98.51%** | **99.48%** |
| `PVS_4` (619 wins) | 80.50% | 89.25% | 84.12% | 91.12% | **99.50%** | **99.47%** |
| `PVS_7` (591 wins) | 87.83% | 88.22% | 85.86% | 86.55% | **98.69%** | **99.50%** |
| **Average** | **82.94%** | **88.19%** | **82.28%** | **86.00%** | **98.58%** | **99.60%** |
| **Avg. F1 / FAR** | 79.37 / 0.22 | 86.59 / 0.09 | 78.17 / 0.09 | 83.76 / 0.48 | **98.64 / 0.32** | — |

### Blind Out-of-Sample Validation (`PVS 5, 6, 8, 9` — Frozen Parameters)

Evaluated on **445,329 completely unseen samples** (`2,053` valid 2-s windows) with zero re-tuning ($\alpha = 1.0, c = 2.5, Z = 3.0$):

| Unseen Dataset | Peak-Z | RMS-3$\sigma$ | BP-ZScore | FFT-3$\sigma$ | **RS-RQI (Frozen)** | **RS-RQI AUC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `PVS_5` (592 wins) | 71.89% | 88.60% | 85.99% | 85.25% | **97.59%** | **99.68%** |
| `PVS_6` (453 wins) | 74.00% | 87.10% | 84.75% | 88.52% | **97.40%** | **99.67%** |
| `PVS_8` (581 wins) | 77.02% | 89.68% | 84.76% | 85.13% | **97.54%** | **99.35%** |
| `PVS_9` (427 wins) | 89.79% | 91.33% | 90.57% | 89.68% | **99.03%** | **99.76%** |
| **Blind Average** | **78.17%** | **89.18%** | **86.52%** | **87.14%** | **97.89%** | **99.62%** |

### Additional Analyses & Limitations

* **Speed Stratification:** Low-speed (`7–30 km/h`) degraded-road recall improves from `61.2%–73.7%` (classical baselines) to **`97.3%`**, while high-speed (`>50 km/h`) smooth specificity remains **`100.0%`**.  
  *Dataset limitation:* In `PVS 1,2,3,4,7`, all `899` windows above `50 km/h` are smooth asphalt (`0` degraded windows).
* **Localized Impulses:** Excess Kurtosis separates localized speed bumps (median `+0.882`) from continuous cobblestone (`-0.058`, Mann-Whitney $p = 1.67\times 10^{-9}$).
* **Outlier Stress Tests (20 Monte Carlo trials):** Under $\sigma = 20\,\mathrm{m/s^2}$ impulsive spikes ($p_{\mathrm{out}} = 5\%$), all 4 baselines collapse to `52.1%–54.6%`, while **RS-RQI preserves `86.06%`** (+31.5 pp). At $p_{\mathrm{out}} = 20\%$ ($\sigma = 12$), **RS-RQI holds `87.38%`**.
* **Real-Time MCU Feasibility:** Measured Python runtime on `PVS_1` is **`0.0394 ms`** per 2-s window (`50,729x` faster than real-time). Theoretical embedded footprint is **~23,550 FLOPs** and **`< 4 KB` RAM** per 2-s window (`~1.1 ms` / `0.06%` CPU load on a `170 MHz` Cortex-M4F MCU such as `STM32G474`).

---

## References (IEEE)

1. J. Menegazzo and A. von Wangenheim, "Road surface type classification based on inertial sensors and machine learning: A comparison between classical and deep machine learning approaches for multi-contextual real-world scenarios," *Computing*, vol. 103, no. 10, pp. 2143–2170, 2021. doi: `10.1007/s00607-021-00914-0`.
2. P. J. Huber, *Robust Statistics*. New York, NY, USA: John Wiley & Sons, 1981.
3. A. M. Zoubir, V. Koivunen, E. Ollila, and M. Muma, *Robust Statistics for Signal Processing*. Cambridge, U.K.: Cambridge Univ. Press, 2018.
4. *Mechanical Vibration — Road Surface Profiles — Reporting of Measured Data*, ISO Standard 8608:2016, 2016.
5. P. D. Welch, "The use of fast Fourier transform for the estimation of power spectra: A method based on time averaging over short, modified periodograms," *IEEE Trans. Audio Electroacoust.*, vol. 15, no. 2, pp. 70–73, Jun. 1967.
