# Section 4.1: Exploratory Data Analysis (EDA) & Biomechanical Characterization
## Empirical Investigation of Train (`HMOG`) and External Test (`BB-MAS`) Datasets

> **Project:** Context-Aware Adaptive Smartphone UI Framework  
> **Target Venue:** IEEE Transactions on Human-Machine Systems (THMS) / ACM TiiS  
> **Associated Notebook:** [01_exploratory_data_analysis_eda.ipynb](file:///C:/adavtive_dataset/01_exploratory_data_analysis_eda.ipynb)  
> **Generated Visualizations:** [paper_figures/eda/](file:///C:/adavtive_dataset/paper_figures/eda/)

---

## 1. Balanced Dataset Overview & Unified Fitts' Law Processing

Both datasets were processed using identical multi-domain biomechanical equations (`generate_ready_dataset.py` & `generate_bbmas_test_dataset.py`) and strictly stratified to an **exact 25% : 25% : 25% : 25% class balance** with **0 missing values** and **0 overlapping subjects**:

* **Training / CV Dataset (`HMOG`):** **5,736 interaction sessions** across **100 unique subjects** ([final_ready_dataset.csv](file:///C:/adavtive_dataset/processed/final_ready_dataset.csv)) — **1,434 sessions per class**.
* **External Unseen Test Dataset (`SU-AIS BB-MAS`):** **3,580 interaction sessions** across **116 completely unseen subjects** ([bbmas_test_ready_dataset.csv](file:///C:/adavtive_dataset/processed/bbmas_test_ready_dataset.csv)) — **895 sessions per class**.
* **Combined Benchmark:** **9,316 balanced sessions** across **216 distinct human subjects** (Split Ratio: Train `49.25%` [80% HMOG], Internal Val `12.32%` [20% HMOG], External Unseen Test `38.43%` [BB-MAS]).

---

## 2. Table 1: Side-by-Side Statistical Summary (Train vs. External Test)

| Dataset Split | Feature Name | Mean | Std Dev | Median | Q25 | Q75 | IQR | Min | Max | Skewness | Kurtosis |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train (HMOG)** | `touch_duration_mean_ms` | 416.50 | 332.92 | 415.62 | 103.66 | 617.70 | 514.04 | 16.00 | 2656.00 | +1.21 | +2.69 |
| **Test (BB-MAS)** | `touch_duration_mean_ms` | 460.43 | 363.45 | 348.37 | 248.25 | 529.67 | 281.42 | 50.67 | 2656.00 | +2.84 | +10.67 |
| **Train (HMOG)** | `swipe_speed_mean_pxps` | 851.96 | 566.82 | 716.56 | 467.03 | 1057.11 | 590.08 | 61.48 | 6874.25 | +2.28 | +10.06 |
| **Test (BB-MAS)** | `swipe_speed_mean_pxps` | 1549.06 | 1040.08 | 1286.09 | 791.44 | 2084.57 | 1293.13 | 60.00 | 8449.38 | +1.29 | +2.18 |
| **Train (HMOG)** | `swipe_distance_mean_px` | 300.45 | 205.37 | 335.75 | 61.89 | 456.36 | 394.47 | 7.50 | 1145.18 | +0.08 | -0.86 |
| **Test (BB-MAS)** | `swipe_distance_mean_px` | 390.05 | 190.45 | 357.72 | 256.95 | 495.81 | 238.85 | 7.50 | 1351.34 | +0.89 | +1.16 |
| **Train (HMOG)** | `typing_speed_kpm` | 182.72 | 61.99 | 175.41 | 135.82 | 223.88 | 88.06 | 50.30 | 400.00 | +0.55 | -0.04 |
| **Test (BB-MAS)** | `typing_speed_kpm` | 195.66 | 38.72 | 192.11 | 168.61 | 219.33 | 50.72 | 99.76 | 400.00 | +0.55 | +0.73 |
| **Train (HMOG)** | `backspace_rate` | 0.11 | 0.05 | 0.11 | 0.07 | 0.15 | 0.07 | 0.00 | 0.32 | +0.80 | +0.62 |
| **Test (BB-MAS)** | `backspace_rate` | 0.11 | 0.07 | 0.11 | 0.06 | 0.15 | 0.09 | 0.00 | 0.50 | +1.14 | +2.70 |
| **Train (HMOG)** | `contact_size_mean` | 0.0249 | 0.0021 | 0.0246 | 0.0234 | 0.0261 | 0.0027 | 0.0175 | 0.0363 | +0.79 | +1.12 |
| **Test (BB-MAS)** | `contact_size_mean` | 0.0275 | 0.0081 | 0.0253 | 0.0191 | 0.0363 | 0.0172 | 0.0175 | 0.0363 | +0.03 | -1.81 |
| **Train (HMOG)** | `touch_x_mean` | 632.83 | 186.88 | 615.97 | 548.07 | 686.61 | 138.54 | 49.00 | 1604.67 | +1.40 | +5.14 |
| **Test (BB-MAS)** | `touch_x_mean` | 783.81 | 336.62 | 862.69 | 604.47 | 1025.28 | 420.81 | 45.00 | 1359.95 | -0.67 | -0.60 |
| **Train (HMOG)** | `touch_y_mean` | 712.48 | 328.10 | 828.35 | 370.57 | 976.01 | 605.44 | 12.00 | 1458.00 | -0.46 | -1.15 |
| **Test (BB-MAS)** | `touch_y_mean` | 689.40 | 267.33 | 677.91 | 469.88 | 858.80 | 388.93 | 127.94 | 1924.05 | +0.78 | +0.83 |
| **Train (HMOG)** | `tap_accuracy` | 0.84 | 0.05 | 0.85 | 0.81 | 0.88 | 0.07 | 0.68 | 0.95 | -0.36 | -0.32 |
| **Test (BB-MAS)** | `tap_accuracy` | 0.83 | 0.05 | 0.84 | 0.80 | 0.87 | 0.07 | 0.66 | 0.96 | -0.43 | -0.21 |
| **Train (HMOG)** | `miss_rate` | 0.16 | 0.05 | 0.15 | 0.12 | 0.19 | 0.07 | 0.05 | 0.32 | +0.36 | -0.32 |
| **Test (BB-MAS)** | `miss_rate` | 0.17 | 0.05 | 0.16 | 0.13 | 0.20 | 0.07 | 0.04 | 0.34 | +0.43 | -0.21 |
| **Train (HMOG)** | `reaction_time_mean_ms` | 368.71 | 90.89 | 357.62 | 299.98 | 432.95 | 132.97 | 180.00 | 680.00 | +0.52 | +0.16 |
| **Test (BB-MAS)** | `reaction_time_mean_ms` | 369.91 | 71.02 | 357.07 | 326.30 | 396.59 | 70.29 | 201.43 | 680.00 | +1.63 | +4.16 |

*(Full CSV available at: [eda_summary_statistics_table.csv](file:///C:/adavtive_dataset/paper_figures/eda/eda_summary_statistics_table.csv))*

---

## 3. Exact Balanced Target Class Distribution (25.0% Per Class)

| Target Class | UI Button Size | Train (`HMOG` — 5,736 Rows) | External Test (`BB-MAS` — 3,580 Rows) |
| :---: | :---: | :---: | :---: |
| **`0`** | **Small (40dp)** | 1,434 (`25.0%`) | 895 (`25.0%`) |
| **`1`** | **Default (48dp)** | 1,434 (`25.0%`) | 895 (`25.0%`) |
| **`2`** | **Large (56dp)** | 1,434 (`25.0%`) | 895 (`25.0%`) |
| **`3`** | **Extra Large (64dp)** | 1,434 (`25.0%`) | 895 (`25.0%`) |

*(Random chance baseline = **25.00%**; standard fixed 48dp static UI accuracy = **25.00%**.)*

---

## 4. EDA Publication Figures (300 DPI)

1. **[fig1_feature_distributions.png](file:///C:/adavtive_dataset/paper_figures/eda/fig1_feature_distributions.png)**: Multi-panel KDE & histogram overlay comparing Train (`HMOG`) and External Test (`BB-MAS`), highlighting natural cross-device domain shift.
2. **[fig2_outlier_boxplots.png](file:///C:/adavtive_dataset/paper_figures/eda/fig2_outlier_boxplots.png)**: Quartile dispersion & outlier boxplots justifying `RobustScaler` over `StandardScaler`.
3. **[fig3_context_impact_sitting_vs_walking.png](file:///C:/adavtive_dataset/paper_figures/eda/fig3_context_impact_sitting_vs_walking.png)**: Split violin comparison showing significant increases in `miss_rate` and `reaction_time_mean_ms` during walking ($p < 0.0001$).
4. **[fig4_class_distribution_balance.png](file:///C:/adavtive_dataset/paper_figures/eda/fig4_class_distribution_balance.png)**: Exact 25% class balance verification across both Train and External Test cohorts.
5. **[fig5_feature_correlation_matrix.png](file:///C:/adavtive_dataset/paper_figures/eda/fig5_feature_correlation_matrix.png)**: Dual-panel Pearson correlation heatmaps across HMOG and BB-MAS.
