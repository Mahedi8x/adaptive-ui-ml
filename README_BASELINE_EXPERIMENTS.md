# Empirical Evaluation & Cross-Dataset Benchmarking Summary
## Cold-Start Adaptive UI Classification (HMOG Train -> Unseen BB-MAS Test)

> **Project:** Context-Aware Adaptive Smartphone UI Framework  
> **Target Venue:** IEEE Transactions on Human-Machine Systems (THMS) / ACM TiiS  
> **Primary Notebook:** [02_cold_start_ml_and_shap_analysis.ipynb](02_cold_start_ml_and_shap_analysis.ipynb)  
> **EDA Notebook:** [01_exploratory_data_analysis_eda.ipynb](01_exploratory_data_analysis_eda.ipynb)

---

## 1. Experimental Protocol (Zero Data Leakage)

* **Training / Internal Validation Cohort (`HMOG`):** **5,736 sessions** from **100 participants**, equally balanced at **25.0% per class** (`1,434` samples per target class `0: 40dp`, `1: 48dp`, `2: 56dp`, `3: 64dp`).
* **External Unseen Test Cohort (`SU-AIS BB-MAS`):** **3,580 sessions** from **116 completely unseen participants** (`0` overlapping users), equally balanced at **25.0% per class** (`895` samples per class).
* **Cross-Validation Strategy:** 5-Fold `GroupKFold` partitioned by `user_id`, supplemented by 5-step random `ShuffleSplit` and 10-seed reproducibility (`SEEDS = [0, 7, 21, 42, 99, 123, 256, 512, 999, 2024]`). `RobustScaler` is fitted strictly on training folds.

---

## 2. Top Models Comparison (5-Fold CV vs. Unseen BB-MAS Test)

| Model | CV Acc (%) | Unseen Test Acc (%) | Macro Acc (%) | Macro F1 (%) | Avg Risk / Tap | Severe Hazard (%) | Inference Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting (Champion)** | **96.13** | **91.87** | **91.87** | **91.86** | **0.0941** | **0.00%** | 0.0099 ms |
| Hybrid Ensemble (XGB+LGBM+Cat) | 96.09 | 91.51 | 91.51 | 91.48 | 0.0955 | 0.03% | 0.0081 ms |
| LightGBM | 96.01 | 91.31 | 91.31 | 91.29 | 0.1008 | 0.03% | 0.0035 ms |
| CatBoost | **96.32** | 90.87 | 90.87 | 90.84 | 0.1025 | 0.03% | 0.0007 ms |
| XGBoost | 95.10 | 90.25 | 90.25 | 90.18 | 0.1168 | 0.00% | 0.0029 ms |
| Random Forest | 91.63 | 86.15 | 86.15 | 85.94 | 0.1684 | 0.00% | 0.0102 ms |
| Decision Tree (CART) | 89.63 | 83.16 | 83.16 | 83.08 | 0.2453 | 0.00% | **0.0001 ms** |
| Extra Trees | 81.59 | 76.45 | 76.45 | 76.36 | 0.2992 | 0.14% | 0.0126 ms |
| MLP Neural Network | 85.30 | 65.20 | 65.20 | 65.24 | 0.5327 | 1.17% | 0.0019 ms |
| K-Nearest Neighbors (KNN) | 75.38 | 58.24 | 58.24 | 57.04 | 0.7983 | 5.92% | 0.0329 ms |
| Logistic Regression | 70.76 | 57.88 | 57.88 | 57.24 | 0.6187 | 3.04% | **0.0001 ms** |
| Support Vector Machine (SVM) | 79.22 | 57.01 | 57.01 | 57.43 | 0.7939 | 4.39% | 0.1215 ms |

---

## 3. Why `HistGradientBoosting` Won Over All Baselines

1. **Best Cross-Dataset Generalization:** Beats XGBoost (`+1.62%`, DM $p < 0.0001$), CatBoost (`+1.01%`, DM $p = 0.0086$), Random Forest (`+5.73%`, DM $p < 0.0001$), and MLP Neural Net (`+26.67%`, DM $p < 0.0001$).
2. **Highest Safety & Zero Severe Hazards:** Achieves **94.62% risk reduction** vs. static 48dp UI (`0.0941` vs `1.7500`) and **0.00% severe ±2/±3 step hazards** (`6.84%` mild `+1` over-sizing, `1.28%` `-1` under-sizing).
3. **Peak Performance When Walking Matters Most:** Walking context accuracy reaches **95.57%** (Macro Accuracy **95.41%**), reducing error rate to just **4.43%** during physical locomotion.
4. **Statistical & Batch-Size Verified:** Tight 2,000-bootstrap 95% CI (**`[91.00%, 92.74%]`**) matching Wilson Score (**`[90.93%, 92.72%]`**), non-overlapping 10-seed 95% CI (**`[90.06%, 90.83%]`**) over XGBoost/RF, and proven Full-Batch histogram advantage over mini-batch chunking and stochastic subsampling.

---

## 4. Reproducibility Instructions

```bash
# 1. Regenerate balanced HMOG train and BB-MAS unseen test datasets (optional)
python generate_ready_dataset.py
python generate_bbmas_test_dataset.py

# 2. Run EDA Notebook
jupyter notebook 01_exploratory_data_analysis_eda.ipynb

# 3. Run Main Benchmarking, SHAP & Verification Notebook (Sections 1-15)
jupyter notebook 02_cold_start_ml_and_shap_analysis.ipynb
```
