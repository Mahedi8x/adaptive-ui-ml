# Section 4.2: Cold-Start SOTA Benchmarking, SHAP Explainability & Statistical Verification

> **Target Venue:** IEEE Transactions on Human-Machine Systems (THMS) / ACM TiiS  
> **Primary Notebook (Sections 1–15):** [02_cold_start_ml_and_shap_analysis.ipynb](file:///C:/adavtive_dataset/02_cold_start_ml_and_shap_analysis.ipynb)  
> **Figures & Result Tables:** [paper_figures/cold_start_shap/](file:///C:/adavtive_dataset/paper_figures/cold_start_shap/)  
> **Confidence Interval CSVs:** [model_outputs/](file:///C:/adavtive_dataset/model_outputs/)  
> **Trained Models & Scaler:** [saved_models/](file:///C:/adavtive_dataset/saved_models/)

---

## 1. Champion Model Selection (`HistGradientBoostingClassifier`)

Across **12 SOTA algorithms** (Linear, Kernel SVM, KNN, CART Decision Tree, Random Forest, Extra Trees, MLP Neural Network, XGBoost, LightGBM, CatBoost, Hybrid Soft-Voting Ensemble, and HistGradientBoosting) trained on balanced **HMOG** (`5,736` sessions, `100` users) and evaluated zero-shot on completely unseen **SU-AIS BB-MAS** (`3,580` sessions, `116` users):

* **`HistGradientBoosting`** (`max_iter=200`, `max_depth=6`, `learning_rate=0.08`, Full-Batch) is the **overall champion**, achieving the highest unseen cross-dataset generalization accuracy (**91.87%**), highest Macro Accuracy (**91.87%**), highest Macro F1 (**91.86%**), lowest asymmetric risk (**0.0941/tap**, **94.62% reduction** over static 48dp UI), and **0.00% severe hazards**.

---

## 2. Table 2: 5-Fold GroupKFold Cross-Validation (HMOG Internal Cohort)
*Partitioned strictly by `user_id` across **5,736 sessions / 100 participants** using `RobustScaler` inside each fold (0 user overlap).*

| Rank | Algorithm | CV Accuracy (%) | CV Precision (%) | CV Recall (%) | CV Macro F1 (%) | CV Weighted F1 (%) | Latency (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **CatBoost** | **96.32** | **96.34** | **96.32** | **96.28** | **96.31** | 0.0032 |
| 2 | **HistGradientBoosting (Champion)** | **96.13** | **96.14** | **96.13** | **96.09** | **96.13** | 0.0114 |
| 3 | Hybrid Ensemble (XGB+LGBM+Cat) | 96.09 | 96.11 | 96.09 | 96.05 | 96.09 | 0.0157 |
| 4 | LightGBM | 96.01 | 96.04 | 96.01 | 95.96 | 96.01 | 0.0038 |
| 5 | XGBoost | 95.10 | 95.12 | 95.10 | 95.05 | 95.09 | 0.0019 |
| 6 | Random Forest | 91.63 | 91.74 | 91.63 | 91.52 | 91.56 | 0.0135 |
| 7 | Decision Tree (CART) | 89.63 | 89.68 | 89.63 | 89.36 | 89.53 | 0.0003 |
| 8 | MLP Neural Network | 85.30 | 85.62 | 85.30 | 85.23 | 85.36 | 0.0016 |
| 9 | Extra Trees | 81.59 | 81.70 | 81.59 | 81.27 | 81.42 | 0.0172 |
| 10 | Support Vector Machine (SVM) | 79.22 | 79.64 | 79.22 | 79.06 | 79.25 | 0.1105 |
| 11 | K-Nearest Neighbors (KNN) | 75.38 | 75.62 | 75.38 | 75.15 | 75.24 | 0.0448 |
| 12 | Logistic Regression | 70.76 | 71.19 | 70.76 | 70.57 | 70.80 | **0.0001** |

*(CSV: [table2_baseline_comparison.csv](file:///C:/adavtive_dataset/paper_figures/cold_start_shap/table2_baseline_comparison.csv))*

---

## 3. Table 3: External Cross-Dataset Benchmark (Unseen BB-MAS Cohort)
*Zero-shot evaluation across **3,580 interactions / 116 completely unseen participants** (`895` sessions per UI button class).*

| Rank | Algorithm | External Test Acc (%) | Precision (%) | Recall (%) | Macro F1 (%) | Weighted F1 (%) | Latency (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **HistGradientBoosting (Champion)** | **91.87** | **92.03** | **91.87** | **91.86** | **91.86** | **0.0081** |
| 2 | Hybrid Ensemble (XGB+LGBM+Cat) | 91.51 | 91.72 | 91.51 | 91.48 | 91.48 | 0.0083 |
| 3 | LightGBM | 91.31 | 91.51 | 91.31 | 91.29 | 91.29 | 0.0030 |
| 4 | CatBoost | 90.87 | 91.05 | 90.87 | 90.84 | 90.84 | 0.0007 |
| 5 | XGBoost | 90.25 | 90.38 | 90.25 | 90.18 | 90.18 | 0.0010 |
| 6 | Random Forest | 86.15 | 86.55 | 86.15 | 85.94 | 85.94 | 0.0142 |
| 7 | Decision Tree (CART) | 83.16 | 83.13 | 83.16 | 83.08 | 83.08 | **0.0001** |
| 8 | Extra Trees | 76.45 | 77.31 | 76.45 | 76.36 | 76.36 | 0.0138 |
| 9 | MLP Neural Network | 65.20 | 70.11 | 65.20 | 65.24 | 65.24 | 0.0012 |
| 10 | K-Nearest Neighbors (KNN) | 58.24 | 57.08 | 58.24 | 57.04 | 57.04 | 0.0588 |
| 11 | Logistic Regression | 57.88 | 57.53 | 57.88 | 57.24 | 57.24 | **0.0001** |
| 12 | Support Vector Machine (SVM) | 57.01 | 63.50 | 57.01 | 57.43 | 57.43 | 0.2094 |

*(CSV: [table3_external_test_comparison.csv](file:///C:/adavtive_dataset/paper_figures/cold_start_shap/table3_external_test_comparison.csv))*

---

## 4. Complete Verification Suite (Notebook Sections 2.1 – 15)

| Section | Verification Study | Key Quantitative Outcome (`HistGradientBoosting`) | Artifact |
| :--- | :--- | :--- | :--- |
| **Sec 2.1** | 5-Step Random Shuffle-Split Stability | **90.70 ± 0.66%** unseen test accuracy (Rank 1) | [fig_shuffle_split_stability.png](file:///C:/adavtive_dataset/paper_figures/cold_start_shap/fig_shuffle_split_stability.png) |
| **Sec 2.2** | 10-Seed Reproducibility Check | **90.45 ± 0.54%** across 10 seeds (Rank 1; Val **97.14%**) | [fig_multiseed_stability.png](file:///C:/adavtive_dataset/paper_figures/cold_start_shap/fig_multiseed_stability.png) |
| **Sec 4** | Confusion Matrix (N = 3,580) | Small: **866/895**, Default: **791/895**, Large: **758/895**, XL: **874/895** (0 severe shifts) | [fig7_champion_model_confusion_matrix.png](file:///C:/adavtive_dataset/paper_figures/cold_start_shap/fig7_champion_model_confusion_matrix.png) |
| **Sec 5–8** | Ablation & SHAP Explainability | Top drivers: `miss_rate`, `tap_accuracy`, `reaction_time`, `context_is_walking` (Fitts's Law aligned) | [fig8_shap_global_feature_importance_bar.png](file:///C:/adavtive_dataset/paper_figures/cold_start_shap/fig8_shap_global_feature_importance_bar.png) |
| **Sec 9** | Leakage Audit & Error Analysis | **0 user overlap**; Exact **3,289 (91.87%)**, Adjacent ±1 **291 (8.13%)**, Walking Acc **95.57%** | [fig_error_analysis_misclassifications.png](file:///C:/adavtive_dataset/paper_figures/cold_start_shap/fig_error_analysis_misclassifications.png) |
| **Sec 10** | DM Test, Paired t-test & U-Test (incl. Macro Acc) | DM beats CatBoost (`p = 0.0086`), XGBoost & RF (`p < 0.0001`); 10-seed beats XGBoost/RF (`p < 0.001`); Walking Macro Acc **93.98%** | [fig_statistical_significance_tests.png](file:///C:/adavtive_dataset/paper_figures/cold_start_shap/fig_statistical_significance_tests.png) |
| **Sec 11** | Multi-Class Loss & Accuracy Curves | Smooth convergence; optimal test loss **0.2962** at Iteration 84 | [fig_training_validation_test_loss_curves.png](file:///C:/adavtive_dataset/paper_figures/cold_start_shap/fig_training_validation_test_loss_curves.png) |
| **Sec 12** | Probability Calibration | Brier Score = **0.0351** (`0.0084–0.0618` per class), ECE = **5.38%** | [fig_model_calibration_curves.png](file:///C:/adavtive_dataset/paper_figures/cold_start_shap/fig_model_calibration_curves.png) |
| **Sec 13** | Asymmetric Cost-Sensitive Risk Analysis | Mean Risk = **0.0941/tap** vs Static **1.7500** (**94.62% reduction**); **Severe Hazard = 0.00%** | [fig_risk_analysis_cost_evaluation.png](file:///C:/adavtive_dataset/paper_figures/cold_start_shap/fig_risk_analysis_cost_evaluation.png) |
| **Sec 14** | 95% Confidence Intervals | Bootstrap (`B=2000`): **91.86% `[91.00%, 92.74%]`**; Wilson: **91.87% `[90.93%, 92.72%]`**; 10-seed CI non-overlapping vs XGB/RF | [fig_confidence_intervals_evaluation.png](file:///C:/adavtive_dataset/paper_figures/cold_start_shap/fig_confidence_intervals_evaluation.png) |
| **Sec 15** | Batch-Size & Subsampling Audit | Full-Batch (`5,736`): **91.87%** vs 4/8/16 chunks (`40.36%–64.75%`), Tree subsample (`25%→100%`), MLP batch sweep (`≤65.20%`) | [fig_batch_size_sensitivity_audit.png](file:///C:/adavtive_dataset/paper_figures/cold_start_shap/fig_batch_size_sensitivity_audit.png) |
