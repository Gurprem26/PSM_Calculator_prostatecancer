# Preoperative Prostate Cancer Positive Surgical Margin (PSM) Risk Calculator

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://prostatecancerpsm.streamlit.app/)
![Status](https://img.shields.io/badge/Status-Research%20Use%20Only-amber)
![Reporting](https://img.shields.io/badge/Reporting-TRIPOD%2BAI-1B365D)
![Python](https://img.shields.io/badge/Python-3.11-3776AB)

**Authors:** Gurpremjit Singh, et al.  
**Associated Manuscript:** *Preoperative prediction of positive surgical margins after robot-assisted radical prostatectomy using multiparametric MRI and PSMA PET/CT: A Machine Learning Analysis*

---

## Live Web Application

Access the interactive calculator via Streamlit Community Cloud:  
👉 **[https://prostatecancerpsm.streamlit.app/](https://prostatecancerpsm.streamlit.app/)**

> **Research Use Only:** This application is intended strictly for academic peer review, preoperative risk counseling discussion, and hypothesis generation. It must **not** be used to direct intraoperative nerve-sparing decisions or treatment modality selection (surgery vs. radiotherapy) pending independent multicenter prospective validation.

---

## Overview

This repository hosts a strictly preoperative, leakage-free clinical prediction calculator estimating patient-level risk of **positive surgical margins (PSM)** prior to **robot-assisted radical prostatectomy (RARP)**.

Developed and internally validated on a contemporary single-institution cohort of **757 patients** (605 training / 152 locked holdout; overall PSM prevalence **20.3%** [154/757]; unifocal 14.3%, multifocal 6.1%), the framework evaluates **14 exclusively preoperative predictors** across clinical, multiparametric MRI (mpMRI), and ⁶⁸Ga-PSMA PET/CT domains:

- **Clinical & Biopsy (5):** Age, BMI, preoperative PSA, percentage of positive biopsy cores, and biopsy ISUP Gleason grade group.
- **Multiparametric MRI (6):** PI-RADS score (v2/v2.1), MRI extraprostatic extension (isolated cT3a), MRI seminal vesicle invasion (cT3b), MRI clinical stage, MRI maximum lesion size, and preoperative prostate volume (cc).
- **⁶⁸Ga-PSMA PET/CT (3):** Continuous SUVmax, PSMA EPE (hierarchical code 2), and PSMA SVI (hierarchical code 3).

All intraoperative variables (including nerve-sparing plane performed) and postoperative radical prostatectomy pathology variables were excluded from every model to prevent data leakage.

---

## Key Validation Findings

### 1. Model Performance (Holdout Test Set, n = 152; 31 PSM Events)

| Algorithm | 5-Fold CV AUC (95% CI) | Holdout AUC (95% CI) | Calibration (Intercept / Slope) | Brier Score | NPV (OOF Youden) | DeLong *p* (vs. RF) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Selected)** | **0.730** (0.612–0.848) | **0.708** (0.599–0.810) | **0.11 / 1.13** | **0.147** | **86.0%** (cutoff 26.1%) | Reference |
| Logistic Regression (L2, Sigmoid) | 0.724 (0.611–0.840) | 0.660 (0.544–0.778) | 0.13 / 0.92 | 0.147 | 84.9% | 0.189 |
| XGBoost (Isotonic) | 0.713 (0.603–0.816) | 0.673 (0.560–0.779) | 0.09 / 0.25 | 0.156 | 84.5% | 0.015* |

*\*Unadjusted for multiple comparisons. Random Forest was not significantly superior to well-specified L2-regularized logistic regression (p = 0.189).*

### 2. Nested Modality Comparison (Random Forest Holdout)

- **Clinical variables alone:** AUC **0.661** (95% CI 0.544–0.774)
- **Clinical + mpMRI:** AUC **0.702** (95% CI 0.591–0.806; **ΔAUC +0.041, DeLong p = 0.016**)
- **Clinical + PSMA PET/CT:** AUC **0.665** (95% CI 0.549–0.772)
- **Clinical + mpMRI + PSMA PET/CT:** AUC **0.708** (95% CI 0.599–0.810; **ΔAUC +0.006 vs. Clinical + mpMRI, DeLong p = 0.585**)

**Takeaway:** Adding mpMRI significantly improved discrimination over clinical variables alone, whereas routinely reported ⁶⁸Ga-PSMA PET/CT variables did not add incremental discrimination beyond clinical + mpMRI and could not substitute for anatomic MRI.

### 3. Interpretability & Decision Curve Analysis (DCA)

- **SHAP Associated Features:** Preoperative PSA, percentage of positive biopsy cores, biopsy ISUP grade group, and MRI clinical stage showed the strongest statistical associations with predicted PSM risk (associations are non-causal); PSMA PET parameters contributed minimally.
- **DCA Net Clinical Benefit:** The Random Forest model demonstrated net benefit over treat-all and treat-none strategies across holdout threshold probabilities of **7–8%**, **11–43%**, and **46–50%**.

---

## Clinical Interpretation & Scope Boundaries

- **Lower Predicted Risk (< 15.0%):** Below both cohort baseline prevalence (20.3%) and the locked out-of-fold Youden threshold (26.1%). Because NPV at the Youden threshold is **86.0%**, approximately **1 in 7** patients classified as lower risk still had a PSM; low predicted risk does *not* automatically support bilateral intrafascial nerve sparing.
- **Moderate / Borderline Risk (15.0%–26.0%):** Within the primary DCA net-benefit zone (11–43%) and near baseline prevalence; useful for contextualizing preoperative patient counseling.
- **Elevated Predicted Risk (≥ 26.1% Youden Cutoff):** Supports structured preoperative discussion of elevated margin risk. A positive surgical margin is neither synonymous with neurovascular bundle invasion nor an automatic indication for adjuvant therapy.
- **No Side-Specific Localization:** Exploratory apical, posterior/posterolateral, and lateral broad-side analyses were unstable due to sparse events; patient-level predictions do not localize laterality or focal margin sites.

---

## Running Locally & Model Artifact Setup

```bash
git clone [https://github.com/](https://github.com/)<your-username>/psm_calculator_prostatecancer.git
cd psm_calculator_prostatecancer
pip install -r requirements.txt
streamlit run app.py
```

### Inference Modes in `app.py`
1. **Exact Random Forest + Live TreeSHAP Mode (Recommended):** Place your exported scikit-learn pipeline (`rf_psm_model.joblib`, containing `{"pipeline": rf_pipeline, "feature_names": [...]}`) in the repository root and include `scikit-learn`, `joblib`, and `shap` in `requirements.txt`.
2. **Preview Fallback Mode:** If `rf_psm_model.joblib` is not present, the app automatically runs an explicitly labeled illustrative preview based on the manuscript's full-cohort multivariable odds ratios (Table 2) anchored to the 20.3% baseline prevalence.

---

## Disclaimer & Limitations

This calculator estimates patient-level PSM risk under the surgical care observed in a single tertiary referral center enriched for high- and very-high-risk disease (49.1% NCCN high/very-high risk). It does not demonstrate that altering dissection planes based on predicted risk reduces PSM, has not been externally validated across institutions or in cohorts treated with perioperative androgen-receptor pathway inhibitors, and must not replace independent clinical judgment.
