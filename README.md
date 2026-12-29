# Hybrid Machine Learning for Low Birth Weight Risk Screening in a Small, Highly Imbalanced Dataset

Reproducibility repository containing the revised analysis code, aggregated CSV results, and publication figures supporting the Round-2 peer-review revision of:

> **Hybrid Machine Learning for Low Birth Weight Risk Screening in a Small, Highly Imbalanced Dataset: Evaluation, Ablation, Calibration, and Interpretability**

> **Privacy Notice:** The raw clinical dataset (`dataset_BBLR_Ibu_Hamil.xlsx`, *n* = 482 maternal health records from Puskesmas Gunung Labuhan, Indonesia, 2024) is **intentionally excluded** from this repository to protect patient confidentiality.

---

## Repository Structure

```text
bblr/
├── README.md
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── bblr_revision_experiments.py   # End-to-end experiment suite (reference script)
│   ├── run_part.py                    # Process-isolated runner (benchmark, ablation, SHAP/perm, calibration, DCA)
│   ├── run_opt_parallel.py            # Parallel 4-optimizer comparison (widened search space, 130 evals/seed)
│   └── build_revision_package.py      # Rebuilds manuscript DOCX tables/figures & response form
├── results/
│   ├── audit_descriptive_stats.csv
│   ├── audit_crosstab_V8.csv
│   ├── audit_crosstab_V9.csv
│   ├── audit_crosstab_V8_V9.csv
│   ├── audit_univariate_tests.csv
│   ├── audit_smote_fractional_check.csv
│   ├── bench_full_11feat.csv          # 6 models x 4 strategies + XGBoost scaling checks (5x5 repeated stratified CV)
│   ├── bench_ablation_no_V8_V9.csv
│   ├── bench_ablation_no_V8.csv
│   ├── bench_ablation_no_V9.csv
│   ├── optimizer_comparison.csv       # AEO_Modified_F2 vs AEO_Standard vs AEO_Eq7_AdaptiveLambda vs RandomSearch
│   ├── interpretability_full_11feat.csv
│   ├── interpretability_no_V8_V9_9feat.csv
│   ├── calibration_summary.csv        # Uncalibrated vs Platt scaling (sigmoid) vs Isotonic regression
│   ├── threshold_tradeoff_per_1k.csv  # TP/FN/FP per 1,000 screened patients
│   └── statistical_tests_revised.csv  # Wilcoxon W, raw p, Bonferroni p, rank-biserial r, 95% bootstrap diff CI
└── figures/
    ├── fig_roc_pr_benchmark.png
    ├── fig_optimizer_convergence.png
    ├── fig_ablation_v8_v9.png
    ├── fig_shap_summary_full_11feat.png
    ├── fig_shap_summary_no_V8_V9_9feat.png
    ├── fig_perm_importance_full_11feat.png
    ├── fig_perm_importance_no_V8_V9_9feat.png
    └── fig_calibration_and_dca.png
```

---

## Dataset Schema (Not Included)

- **Setting:** Puskesmas Gunung Labuhan, Indonesia (2024 retrospective study), 482 distinct pregnancies, 0 missing values, 0 duplicates.
- **Timing:** Maternal and obstetric predictors recorded at 5 months of gestation; birth weight obtained after delivery.
- **Outcome (`Kategori`):** Low birth weight (`< 2,500 g` = `1`, 26 cases [5.39%]; `≥ 2,500 g` = `0`, 456 cases [94.61%]; imbalance ratio 17.5:1).
- **Predictors (`V1`–`V11`):**
  - `V1`: Maternal body weight (kg)
  - `V2`: Maternal height (cm)
  - `V3`: Systolic blood pressure (mmHg)
  - `V4`: Diastolic blood pressure (mmHg)
  - `V5`: Mid-upper arm circumference / MUAC (cm)
  - `V6`: Uterine fundal height (cm)
  - `V7`: Fetal heart rate (bpm)
  - `V8`: Tetanus toxoid (TT) immunization status (`0` = incomplete, `1` = complete)
  - `V9`: Iron supplementation frequency (`0` = never, `1` = sometimes, `2` = regularly)
  - `V10`: Maternal age (years)
  - `V11`: Gravidity (total number of pregnancies including current pregnancy)

---

## Key Verified Findings

- **Repeated Stratified 5×5 CV (nested inner 3-fold OOF threshold targeting recall ≥ 0.80):**
  - Unresampled **CatBoost** achieved the highest ROC-AUC (**0.935**, 95% CI 0.881–0.971) and AUPRC (**0.396**), Brier **0.041**.
  - Class-weighted **CatBoost** achieved the highest F1-score (**0.551**; recall **0.900**; 73.9 FP/1,000).
  - Class-weighted **XGBoost** achieved ROC-AUC **0.920**, AUPRC **0.348**, F1 **0.535**, and the lowest false-positive burden (**67.6 FP/1,000**), matching or exceeding **SMOTE-Tomek** (AUPRC **0.327**, F1 **0.501**) and **SMOTENC** (AUPRC **0.323**, F1 **0.511**).
- **Calibration:** Raw XGBoost achieved the best Brier score (**0.040**); Platt scaling (`sigmoid`) improved calibration of weighted/resampled XGBoost (`0.050–0.058` → `0.043–0.045`).
- **Optimizer Comparison (widened search space, 130 evaluations × 5 seeds):** `AEO_Modified_F2`, `AEO_Standard`, `AEO_Eq7_AdaptiveLambda`, and `RandomSearch` achieved comparable performance (ROC-AUC 0.959–0.965), selecting much lower `learning_rate` (0.016–0.038) and higher `reg_alpha` (2.46–4.44) than the original constrained bounds.
- **Unresampled Interpretability & Ablation:** `V9 = 1` contained 26/26 LBW cases and `V8 = 1` contained 25/26 LBW cases in the raw data. Removing `V8` and `V9` collapsed discrimination across all six models to chance level (ROC-AUC 0.452–0.571). These counterintuitive associations reflect probable confounding, selection bias, or local recording practices rather than causal risk factors.

---

## Reproducing the Experiments

1. Install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Place your authorized copy of `dataset_BBLR_Ibu_Hamil.xlsx` locally (outside version control) and update `DATA_PATH` in `scripts/run_part.py` and `scripts/run_opt_parallel.py`.
3. Run the modular pipeline (using `OMP_NUM_THREADS=1` to avoid OpenMP contention across libraries):
   ```bash
   OMP_NUM_THREADS=1 python -u scripts/run_part.py bench full_11feat XGBoost None,ClassWeight,SMOTE-Tomek,SMOTENC,Scaled+SMOTE-Tomek,Scaled+SMOTENC
   OMP_NUM_THREADS=1 python -u scripts/run_part.py interp
   OMP_NUM_THREADS=1 python -u scripts/run_opt_parallel.py AEO_Modified_F2
   OMP_NUM_THREADS=1 python -u scripts/run_opt_parallel.py AEO_Standard
   OMP_NUM_THREADS=1 python -u scripts/run_opt_parallel.py AEO_Eq7_AdaptiveLambda
   OMP_NUM_THREADS=1 python -u scripts/run_opt_parallel.py RandomSearch
   python scripts/run_opt_parallel.py merge
   OMP_NUM_THREADS=1 python -u scripts/run_part.py post
   ```

Random seeds: base split seed `42`, repeated CV seeds `42–46`, optimizer seeds `42–46`, bootstrap resamples `2,000` (seed `42`).