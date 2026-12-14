# Adaptive Smartphone UI — পুরো প্রজেক্টের কাজের হিস্ট্রি (Teammate Handoff)

> **প্রজেক্ট:** Context-Aware Adaptive Smartphone UI Framework (Cold-Start ML + Explainability)
> **টার্গেট জার্নাল:** IEEE Transactions on Human-Machine Systems (THMS) / ACM TiiS
> **GitHub Repo:** https://github.com/Mahedi8x/adaptive-ui-ml (`main` branch)
> **লোকাল ফোল্ডার:** `C:\adavtive_dataset`
> **Python Env:** `C:\Users\Mehedi\anaconda4\envs\tf-gpu\python.exe` (অন্য Python দিলে `.pkl` লোডে version mismatch হয়)

---

## ১. প্রজেক্টটা আসলে কী?

ইউজার বসে আছে নাকি হাঁটছে, আঙুল কতটা কাঁপছে, কত মিস-ট্যাপ হচ্ছে — এসব টাচ/টাইপিং প্যাটার্ন দেখে ফোন নিজে থেকেই ঠিক করবে বাটন কত বড় হবে:

| Class | বাটন সাইজ | কখন |
| :---: | :--- | :--- |
| `0` | Small (40dp) | শান্তভাবে বসে আছে, একুরেসি ভালো |
| `1` | Default (48dp) | স্বাভাবিক অবস্থা |
| `2` | Large (56dp) | হাঁটছে / হালকা কাঁপুনি |
| `3` | Extra Large (64dp) | দ্রুত হাঁটছে, মিস রেট অনেক বেশি |

**Tier 1 (শেষ):** Cold-Start ML — নতুন ইউজার এলে কোনো ট্রেনিং ছাড়াই প্রথম সেশন থেকে সঠিক সাইজ দেয়।
**Tier 2 (পরের টার্গেট):** Online RL (Warm-Started LinUCB / DQL) + Android OS `AccessibilityService` ইন্টিগ্রেশন।

---

## ২. ডেটাসেট ও স্প্লিট

| অংশ | ডেটাসেট | রো | ইউজার | ক্লাস ব্যালেন্স |
| :--- | :--- | :---: | :---: | :--- |
| Train / CV | **HMOG** | 5,736 | 100 | প্রতি ক্লাসে 1,434 (25%) |
| External Unseen Test | **SU-AIS BB-MAS** | 3,580 | 116 | প্রতি ক্লাসে 895 (25%) |
| **মোট** | | **9,316** | **216** | **0 ইউজার ওভারল্যাপ** |

**গ্লোবাল অনুপাত:** Train 49.25% (4,588) : Val 12.32% (1,148) : Unseen Test 38.43% (3,580)

**যে স্প্লিট মেথডগুলো ব্যবহার হয়েছে:**
1. `GroupKFold(n_splits=5)` — `user_id` ধরে 80/20, ফোল্ডের ভেতরে `RobustScaler` ফিট (জিরো লিকেজ)
2. `ShuffleSplit(n_splits=5, test_size=0.20)` — 5-step স্টেবিলিটি
3. `StratifiedShuffleSplit` × 10 seeds `[0, 7, 21, 42, 99, 123, 256, 512, 999, 2024]`
4. Final: পুরো HMOG-এ ট্রেইন → পুরো BB-MAS-এ টেস্ট

---

## ৩. Feature Engineering (13টি ইনপুট ফিচার)

স্ক্রিপ্ট: `generate_ready_dataset.py` (HMOG) ও `generate_bbmas_test_dataset.py` (BB-MAS) — দুইটাতে **হুবহু একই ফর্মুলা**।

1. **Raw → Session ফিচার:** `context_is_walking`, `touch_duration_mean_ms`, `swipe_speed_mean_pxps`, `swipe_distance_mean_px`, `typing_speed_kpm`, `backspace_rate`, `contact_size_mean`, `touch_x_mean`, `touch_y_mean`
   - BB-MAS-এ 120-keypress উইন্ডো; accelerometer `|mag − median| > 0.25` হলে walking
2. **User + Context-aware imputation:** মিসিং ভ্যালু ওই ইউজারেরই Sitting/Walking median দিয়ে
3. **Derived biomechanical ফিচার:** `miss_rate`, `tap_accuracy`, `reaction_time_mean_ms`, `reaction_time_norm`
4. **Physical range clipping + `RobustScaler`** (median/IQR, আউটলায়ার-সেফ — EDA boxplot দিয়ে justify করা)

> ⚠️ **নোট:** `tap_accuracy = 1 − miss_rate` এবং `reaction_time_mean_ms ≈ reaction_time_norm` (r ≈ ±1.00)। RL স্টেটে এই 2টা বাদ দিয়ে 11টা ফিচার রাখা ভালো হবে।

---

## ৪. মূল ফলাফল — Champion: `HistGradientBoostingClassifier`

Params: `max_iter=200, max_depth=6, learning_rate=0.08`, Full-Batch

| মেট্রিক | ফলাফল |
| :--- | :--- |
| 5-Fold GroupKFold CV (HMOG) | **96.13%** (CatBoost 96.32%) |
| **Unseen BB-MAS Test** | **91.87%** Acc / **91.87%** Macro Acc / **91.86%** Macro F1 |
| Sitting vs Walking | Sitting **89.31%** / Walking **95.57%** |
| Shuffle-Split / 10-Seed | 90.70 ± 0.66% / 90.45 ± 0.54% |
| Bootstrap 95% CI (B=2,000) | **91.86% [91.00%, 92.74%]** |
| Wilson Score 95% CI | **91.87% [90.93%, 92.72%]** |
| 10-Seed t-CI (df=9) | **90.45% [90.06%, 90.83%]** |
| Calibration | Brier **0.0351**, ECE **5.38%** |
| **ROC AUC (OvR Macro)** | **0.9887** (Small 0.9994, Default 0.9866, Large 0.9738, XL 0.9949) |
| Error Direction | Exact 91.87% (3,289) · +1 Over 6.84% (245) · −1 Under 1.28% (46) · **Severe ±2/±3 = 0.00%** |
| Cost-Sensitive Risk | **0.0941/tap** vs Static 48dp **1.7500** → **94.62% রিস্ক কমেছে** |
| Inference | ~**0.0099 ms/sample** |

**Confusion Matrix (BB-MAS):** `[[866, 29, 0, 0], [6, 791, 98, 0], [0, 19, 758, 118], [0, 0, 21, 874]]`

### 12-মডেল External Test র‍্যাঙ্কিং (BB-MAS)
| Rank | Model | Test Acc | Macro AUC |
| :---: | :--- | :---: | :---: |
| 1 | **HistGradientBoosting** | **91.87** | 0.9887 |
| 2 | Hybrid Ensemble (XGB+LGBM+Cat) | 91.51 | 0.9898 |
| 3 | LightGBM | 91.31 | 0.9891 |
| 4 | CatBoost | 90.87 | 0.9904 |
| 5 | XGBoost | 90.25 | 0.9850 |
| 6 | Random Forest | 86.15 | 0.9755 |
| 7 | Decision Tree | 83.16 | 0.9392 |
| 8 | Extra Trees | 76.45 | 0.9430 |
| 9 | MLP | 65.20 | 0.8975 |
| 10 | KNN | 58.24 | 0.8210 |
| 11 | Logistic Regression | 57.88 | 0.8494 |
| 12 | SVM | 57.01 | 0.8499 |

---

## ৫. Statistical Tests কোথায় কী

| টেস্ট | কোথায় | কী প্রমাণ করে |
| :--- | :--- | :--- |
| Welch's independent **t-test** | EDA Cell 11 | হাঁটলে `miss_rate`/`touch_duration` আসলেই বদলায় |
| **Diebold-Mariano** | Sec 10 | HistGB > CatBoost (p=0.0086), XGBoost/RF/বাকিরা (p<0.0001); LightGBM (p=0.0588) ও Hybrid (p=0.1959) comparable |
| **Paired t-test** (10 seeds) | Sec 10 | HistGB > XGBoost (t=8.00) ও RF (t=24.30), p<0.0001 |
| **Mann-Whitney U** | Sec 10 | 10-seed তুলনা + Sitting vs Walking-এ 12টা ফিচারে p<0.0001 |
| Student's t-distribution | Sec 14 | 10-seed 95% CI |

`p < 0.05` = পার্থক্যটা লাক না, আসল।

---

## ৬. নোটবুক স্ট্রাকচার — `02_cold_start_ml_and_shap_analysis.ipynb` (Section 1–16)

| Sec | কাজ | ফিগার |
| :--- | :--- | :--- |
| 1 | Dataset load + split ratio | — |
| 2 / 2.1 / 2.2 | GroupKFold CV / Shuffle-Split / 10-Seed | `fig_shuffle_split_stability.png`, `fig_multiseed_stability.png` |
| 3 | Full HMOG → BB-MAS test + model save | — |
| 4 | Model comparison + **Bubble Confusion Matrix** | `fig6_...`, `fig7_...` |
| 5 | Feature Ablation | `fig_feature_ablation_comparison.png` |
| 6 | **Class-wise SHAP Cleveland Dot Plot** | `fig8_...` |
| 7 | SHAP Beeswarm (Large 56dp) | `fig9_...` |
| 8 | **Dual-panel single-user SHAP** (hmog_342329 Sitting→48dp vs bbmas_49 Walking→56dp) | `fig10_...` |
| 9 | Leakage check + **Signed Step-Error (−3..+3)** | `fig_error_analysis_misclassifications.png` |
| 10 | DM / Paired t / Mann-Whitney U | `fig_statistical_significance_tests.png` |
| 11 | Loss & Accuracy curves | `fig_training_validation_test_loss_curves.png` |
| 12 | Calibration (Brier, ECE) | `fig_model_calibration_curves.png` |
| 13 | **Bubble Penalty Matrix + Risk Reduction Ranking** | `fig_risk_analysis_cost_evaluation.png` |
| 14 | **3-Panel CI (Bootstrap KDE + Wilson, 10-Seed Forest, Per-Class F1)** | `fig_confidence_intervals_evaluation.png` |
| 15 | Batch-Size & Subsampling audit | `fig_batch_size_sensitivity_audit.png` |
| 16 | **Multi-Class OvR ROC AUC** (নতুন) | `fig_roc_auc_multiclass_comparison.png` |

সব ফিগার: `paper_figures/cold_start_shap/` (300 DPI)। EDA ফিগার: `paper_figures/eda/` (Fig 1 = Shaded KDE + median, Fig 5 = Lower-triangle bubble correlation)।

### Asymmetric Cost Matrix (Sec 13)
ছোট বাটন দেওয়া (under-sizing) বড় দেওয়ার চেয়ে বেশি বিপজ্জনক:
```
          Pred: 40  48  56  64
True 40dp:       0   1   3   6
True 48dp:       2   0   1   3
True 56dp:       4   2   0   1
True 64dp:       8   4   2   0
```

---

## ৭. টাইমলাইন — কী কী কাজ হয়েছে (Git commits)

1. **Section 10:** Macro Accuracy, Macro F1, Sitting/Walking Macro Acc যোগ করা হলো DM/t/U টেস্টে (`1b5e3f3`)
2. **Section 14:** Bootstrap + Wilson + 10-Seed CI যোগ (`0e6e1ca`, `00a2d7f`)
3. **Section 15:** আগের RL Adaptation Curve **বাদ** (RL তখন ব্যবহার করছিলাম না) (`b88f1ac`) → তার জায়গায় Batch-Size audit (`26a03a6`)
4. **Repo cleanup:** 12টা হেল্পার `.py` ডিলিট, শুধু 4টা মূল কোড ফাইল রাখা; কমেন্ট short Banglish করা (`8ec6ca1`)
5. **README sync** সঠিক নম্বর দিয়ে (`a3735ac`)
6. **সব টাইটেল natural student-style** (`SOTA`, `CONFIRMED`, `====` banner বাদ) + পুরো নোটবুক রি-রান (`6a4adc0`)
7. **ফিগার আপগ্রেড (কোড + PNG + নোটবুক আউটপুট একসাথে):**
   - EDA Fig 1 Shaded KDE (`bb4704d`), EDA Fig 5 Bubble Correlation (`175d718`)
   - Fig 7 Bubble Confusion Matrix (`56ed281`), Fig 8 SHAP Cleveland Dot (`06de217`)
   - Fig 10 Dual-panel SHAP (`e5e5fa1`), Error Analysis Signed Step (`6cce8fb`)
   - Risk Bubble Penalty (`4e64cf7`), CI 3-Panel IEEE (`fbfbd1e`)
8. **GitHub cleanup + push:** 9টা লিগ্যাসি ফাইল ডিলিট (`Decision_Tree.pkl`, `Support_Vector_Machine.pkl`, `XGBoost_Proposed.pkl`, `feature_scaler.pkl`, পুরনো 5টা figure/csv), README-তে GitHub-safe relative link (`795b6e8`)
9. **Section 16 ROC AUC** যোগ + push (`673dd5d`)

---

## ৮. Related Paper Review — Jiang et al., *Scientific Reports* 2025

**"Adaptive UIs for wearable medical devices using Deep Q-Learning + Golden Jackal Optimization"**

| | ওদের পেপার | আমাদের |
| :--- | :--- | :--- |
| ডিভাইস | Wearable medical UI | Smartphone button size |
| ডেটা | MHealth + REALDISP (বডি সেন্সর) + **simulated** users | আসল টাচ ডেটা: HMOG → **unseen** BB-MAS |
| মডেল | DQL + GJO, **45 epochs** লাগে converge হতে | HistGB, instant cold-start |
| ভেরিফিকেশন | Loss, ROC AUC **0.92**, simulated TCT/ER/US | 12-model, SHAP, calibration, risk, DM/t/U, CI, ROC AUC **0.9887** |

**"45 epochs" মানে:** RL মডেলকে পুরো ট্রেনিং ডেটা 45 বার পড়িয়ে তবেই পলিসি স্থির হয় — তাই নতুন ইউজারে সাথে সাথে নিরাপদ না। আমাদের মডেল অফলাইনে আগে থেকেই ট্রেইন্ড, তাই প্রথম সেশন থেকেই কাজ করে।

**পেপারে কী লিখব:** এই পেপারকে cite করে গ্যাপ দেখানো — simulated, no cold-start, no cross-dataset validation, no explainability।

---

## ৯. পরবর্তী ধাপ (Next Targets)

### Member 1 (ML/RL)
- [ ] `03_online_rl_adaptation.ipynb` বানানো — 116 জন unseen BB-MAS ইউজারের সেশন স্ট্রিমে তুলনা:
  - Static 48dp · Pure ε-greedy/Thompson · Pure DQL (Jiang-style) · **HistGB + Warm-Started LinUCB (Proposed)**
  - মেট্রিক: Cumulative Reward/Regret, Severe Hazard during exploration, Adaptation speed
- [ ] Reward: `R = w1·TapSuccess − w2·AsymmetricRisk − w3·UI_FlickerPenalty`
- [ ] RL স্টেট: 11টা non-redundant ফিচার + `prev_button_size` (+ চাইলে `thumb_reach_dist`, `walk × contact` tremor index)
- [ ] Calibration figure নতুন স্টাইলে আপডেট (4টা অপশন বানানো আছে, এখনো বাছাই হয়নি)

### Member 2 (Android OS)
- [ ] `AdaptiveAccessibilityService` — 3 সেকেন্ড/5 টাচের রোলিং বাফারে 13 ফিচার হিসাব
- [ ] মডেল অন-ডিভাইস (ONNX) + `robust_feature_scaler` প্যারামিটার
- [ ] Output → hitbox padding: `0 → +0dp`, `1 → +4dp`, `2 → +8dp`, `3 → +12dp`
  ```java
  Rect r = new Rect(); node.getBoundsInScreen(r);
  r.inset(-dpToPx(pad), -dpToPx(pad));
  // টাচ এক্সপ্যান্ডেড বাউন্ডারির ভেতরে পড়লে:
  node.performAction(AccessibilityNodeInfo.ACTION_CLICK);
  ```
- [ ] Layer 1: Launcher/System UI · Layer 2: In-app (Facebook/Chrome) — কোনো অ্যাপের সোর্স কোড না বদলে

> ⚠️ `ADAPTIVE_UI_PROJECT_SPEC_AND_MEMBER_HANDOFF_BN.md` আর `RESEARCH_PROPOSAL_SUPERVISOR.md`-এ **পুরনো** সংখ্যা আছে (7,426 rows, 141 users, XGBoost 99.57%, Touchalytics)। **সঠিক সংখ্যা এই ফাইল আর README-গুলোতে।**

---

## ১০. রিপোজিটরি ফাইল ম্যাপ

```text
adaptive-ui-ml/
├── generate_ready_dataset.py            # HMOG → processed/final_ready_dataset.csv
├── generate_bbmas_test_dataset.py       # BB-MAS → processed/bbmas_test_ready_dataset.csv
├── 01_exploratory_data_analysis_eda.ipynb
├── 02_cold_start_ml_and_shap_analysis.ipynb   # Section 1–16
├── raw_data/{hmog,bbmas}/
├── processed/
├── saved_models/        # HistGradientBoosting.pkl, robust_feature_scaler.pkl + 11 baseline
├── paper_figures/{eda,cold_start_shap}/
├── model_outputs/       # CI ও prediction CSV
├── README.md · README_EDA_ANALYSIS.md · README_COLD_START_AND_SHAP.md · README_BASELINE_EXPERIMENTS.md
└── PROJECT_FULL_HISTORY_BN.md   # এই ফাইল
```

**রান করার নিয়ম:**
```bash
python generate_ready_dataset.py
python generate_bbmas_test_dataset.py
jupyter notebook 01_exploratory_data_analysis_eda.ipynb
jupyter notebook 02_cold_start_ml_and_shap_analysis.ipynb
```

**কোডিং কনভেনশন:** কমেন্ট short Banglish, টাইটেল simple English; ফিগার বদলালে **নোটবুকের কোডও বদলাতে হবে** এবং সেল রি-রান করতে হবে (শুধু PNG বদলানো যাবে না)।
