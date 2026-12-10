# Adaptive Smartphone UI Dataset & Cold-Start ML Pipeline

এই রিপোজিটরিতে **HMOG (Train)** এবং **SU-AIS BB-MAS (100% Unseen External Test)** ডেটাসেট, প্রি-প্রসেসড ব্যালেন্সড ডেটাসেট, **১২টি ML মডেলের বেঞ্চমার্কিং**, **SHAP Explainability**, এবং সম্পূর্ণ **Statistical, Calibration, Risk, 95% Confidence Interval ও Batch-Size ভেরিফিকেশন** সংরক্ষিত আছে।

---

## 📁 প্রজেক্ট ফোল্ডার স্ট্রাকচার

```text
adaptive-ui-ml/
├── raw_data/
│   ├── hmog/
│   │   ├── hmog_activity_features.csv          (১০০ জন ইউজারের র সেশন ডেটা)
│   │   └── hmog_user_profiles.csv              (১০০ জন ইউজারের প্রোফাইল)
│   └── bbmas/
│       ├── bbmas_activity_features.csv         (১১৬ জন আনসিন ইউজারের র অ্যাক্টিভিটি ডেটা)
│       └── bbmas_user_profiles.csv             (১১৬ জন ইউজারের প্রোফাইল)
├── processed/
│   ├── final_ready_dataset.csv                 (Train/Val: HMOG — ৫,৭৩৬ রো, ১০০ ইউজার, প্রতি ক্লাসে ২৫% [১,৪৩৪])
│   └── bbmas_test_ready_dataset.csv            (External Test: BB-MAS — ৩,৫৮০ রো, ১১৬ ইউজার, প্রতি ক্লাসে ২৫% [৮৯৫])
├── saved_models/
│   ├── HistGradientBoosting.pkl                (Champion Cold-Start Model — 91.87% Unseen Test Acc)
│   ├── robust_feature_scaler.pkl               (HMOG-এ ফিটকৃত RobustScaler — জিরো লিকেজ)
│   └── ...                                     (বাকি ১১টি বেসলাইন মডেল: Hybrid Ensemble, LightGBM, CatBoost, XGBoost, RF, MLP, SVM ইত্যাদি)
├── paper_figures/
│   ├── eda/                                    (EDA ফিগার fig1–fig5 ও summary table CSV)
│   ├── cold_start_shap/                        (সব মূল ফিগার fig6–fig10, Error, Calibration, Risk, CI, Batch-Size ও CSV টেবিল)
│   ├── fig_feature_ablation_comparison.png     (ফিচার অ্যাবলেশন ফিগার)
│   └── feature_ablation_experiment_results.csv (ফিচার অ্যাবলেশন টেবিল)
├── model_outputs/                              (৯৫% Confidence Interval ও টেস্ট প্রেডিকশন CSV)
├── generate_ready_dataset.py                   (HMOG -> final_ready_dataset.csv স্ক্রিপ্ট)
├── generate_bbmas_test_dataset.py              (BB-MAS -> bbmas_test_ready_dataset.csv স্ক্রিপ্ট)
├── 01_exploratory_data_analysis_eda.ipynb      (সম্পূর্ণ EDA নোটবুক)
└── 02_cold_start_ml_and_shap_analysis.ipynb    (মূল ১২-মডেল বেঞ্চমার্ক, SHAP ও Section 1–15 ভেরিফিকেশন নোটবুক)
```

---

## 🏆 মূল ফলাফল ও চ্যাম্পিয়ন মডেল (`HistGradientBoosting`)

| মূল্যায়ন ধাপ / মেট্রিক | ফলাফল |
| :--- | :--- |
| **Champion Model** | **`HistGradientBoostingClassifier`** (`max_iter=200, max_depth=6, lr=0.08`, Full-Batch `5,736`) |
| **5-Fold GroupKFold CV (HMOG)** | **96.13%** Accuracy \| **96.09%** Macro F1 \| **96.13%** Weighted F1 |
| **Unseen BB-MAS External Test (116 Users, 3,580 Taps)** | **91.87%** Accuracy \| **91.87%** Macro Accuracy \| **91.86%** Macro F1 |
| **Context Breakdown (Sitting vs. Walking)** | Sitting: **89.31%** (Macro **88.96%**) \| Walking: **95.57%** (Macro **95.41%**) |
| **5-Step Shuffle-Split / 10-Seed Stability** | Shuffle-Split: **90.70 ± 0.66%** \| 10-Seed: **90.45 ± 0.54%** (`95% CI: [90.06%, 90.83%]`) |
| **Bootstrap 95% CI (B = 2,000) & Wilson CI** | Bootstrap: **91.86% `[91.00%, 92.74%]`** \| Wilson Score: **91.87% `[90.93%, 92.72%]`** |
| **Error Direction & Cost-Sensitive Risk** | Exact Match: **91.87%** (`3,289`) \| `+1` Over-Size: **6.84%** (`245`) \| `-1` Under-Size: **1.28%** (`46`) \| **Severe ±2/±3 Hazard = 0.00%** \| **94.62% Risk Reduction** (`0.0941` vs Static `1.7500`) |
| **Probability Calibration** | Brier Score: **0.0351** \| Expected Calibration Error (ECE): **5.38%** |
| **Multi-Class ROC AUC (OvR)** | **0.9887** Macro AUC (`Small 0.9994`, `Default 0.9866`, `Large 0.9738`, `XL 0.9949`) |
| **Inference Speed** | **0.0099 ms / sample** (Android 60 FPS `16.6 ms` বাজেটের তুলনায় তাৎক্ষণিক) |

---

## 🖼️ আপডেটেড IEEE-স্টাইল ফিগার (300 DPI)

| ফিগার | ভিজ্যুয়ালাইজেশন স্টাইল | ফাইল |
| :--- | :--- | :--- |
| **EDA Fig 1** | Shaded KDE Density Curves with Median Markers (HMOG vs. BB-MAS) | [fig1_feature_distributions.png](paper_figures/eda/fig1_feature_distributions.png) |
| **EDA Fig 5** | Lower-Triangle Bubble-Size Pearson Correlation Matrix | [fig5_feature_correlation_matrix.png](paper_figures/eda/fig5_feature_correlation_matrix.png) |
| **Fig 7** | Bubble Confusion Matrix with Non-Overlapping Error Labels | [fig7_champion_model_confusion_matrix.png](paper_figures/cold_start_shap/fig7_champion_model_confusion_matrix.png) |
| **Fig 8** | Class-Wise SHAP Attribution Cleveland Dot Plot (4 UI Classes) | [fig8_shap_global_feature_importance_bar.png](paper_figures/cold_start_shap/fig8_shap_global_feature_importance_bar.png) |
| **Fig 10** | Dual-Panel Single-User SHAP Attribution (HMOG Sitting `48dp` vs. Unseen BB-MAS Walking `56dp`) | [fig10_shap_waterfall_individual_sample.png](paper_figures/cold_start_shap/fig10_shap_waterfall_individual_sample.png) |
| **Error Analysis** | Signed Step-Error (`-3` to `+3`) & 100% Stacked Context Bars | [fig_error_analysis_misclassifications.png](paper_figures/cold_start_shap/fig_error_analysis_misclassifications.png) |
| **Risk Analysis** | Bubble Penalty Cost Matrix & Risk Reduction Ranking (`94.62%`) | [fig_risk_analysis_cost_evaluation.png](paper_figures/cold_start_shap/fig_risk_analysis_cost_evaluation.png) |
| **Confidence Intervals** | 3-Panel Bootstrap KDE + Wilson Score CI, 10-Seed Forest & Per-Class F1 Intervals | [fig_confidence_intervals_evaluation.png](paper_figures/cold_start_shap/fig_confidence_intervals_evaluation.png) |
| **ROC AUC Analysis** | Per-Class One-vs-Rest ROC Curves (with Top-Left Zoom) & 12-Model AUC Ranking (`0.9887`) | [fig_roc_auc_multiclass_comparison.png](paper_figures/cold_start_shap/fig_roc_auc_multiclass_comparison.png) |

---

## 📊 ডেটাসেট কলাম ও বায়োমেকানিক্যাল ফিচার (`13 Input Features + Target`)

| কলামের নাম | ধরন | মান / রেঞ্জ | বিবরণ |
| :--- | :--- | :--- | :--- |
| `user_id`, `session_id`, `source_dataset` | Metadata | String | ইউজার আইডি (`hmog_xxx` / `bbmas_xxx`), সেশন ও সোর্স (`0` ইউজার ওভারল্যাপ) |
| `context_is_walking` | Binary Feature | `0` (Sitting), `1` (Walking) | ইউজার স্থির বসে আছে নাকি হাঁটছে |
| `touch_duration_mean_ms` | Float Feature | `16 – 2656` ms | স্ক্রিনে আঙুল রাখার গড় সময় |
| `swipe_speed_mean_pxps` | Float Feature | `60 – 8449+` px/s | সোয়াইপ বা স্ক্রোল করার গড় গতি |
| `swipe_distance_mean_px` | Float Feature | `7.5 – 1351+` px | প্রতি সোয়াইপে অতিক্রান্ত দূরত্ব |
| `typing_speed_kpm` | Float Feature | `50 – 400` KPM | টাইপিং গতি (Keys Per Minute) |
| `backspace_rate` | Float Feature | `0.0 – 0.50` | ব্যাকস্পেস চাপার হার (টাইপিং ভুল) |
| `contact_size_mean` | Float Feature | `0.0175 – 0.0363` | স্ক্রিনে আঙুলের স্পর্শ-ক্ষেত্রফল |
| `touch_x_mean`, `touch_y_mean` | Float Feature | Pixel coords | স্ক্রিনে ট্যাপের X, Y অবস্থান (Thumb Reach) |
| `tap_accuracy` | Float Feature | `0.0 – 1.0` | সঠিক ট্যাপের অনুপাত (`1 - miss_rate`) |
| `miss_rate` | Float Feature | `0.0 – 0.40` | টার্গেট মিস হওয়ার হার |
| `reaction_time_mean_ms`, `reaction_time_norm` | Float Feature | `180 – 680` ms / `[0, 1]` | কগনিটিভ-মোটর রিঅ্যাকশন টাইম ও নরমালাইজড মান |
| **`target_button_size`** | **Target Label** | **`0, 1, 2, 3` (25% each)** | **`0`:** Small (40dp) \| **`1`:** Default (48dp) \| **`2`:** Large (56dp) \| **`3`:** Extra Large (64dp) |

---

## 📚 অন্যান্য ডকুমেন্টেশন
* **EDA রিপোর্ট:** [README_EDA_ANALYSIS.md](README_EDA_ANALYSIS.md)
* **Cold-Start বেঞ্চমার্ক, SHAP ও সেকশন ৯–১৫ বিস্তারিত:** [README_COLD_START_AND_SHAP.md](README_COLD_START_AND_SHAP.md)
* **বেসলাইন এক্সপেরিমেন্ট সামারি:** [README_BASELINE_EXPERIMENTS.md](README_BASELINE_EXPERIMENTS.md)
