# Who Is Missed by Chronic Kidney Disease Screening? Undiagnosed CKD by Income and Ethnicity, NHANES

Code and aggregated results of the study **Who Is Missed by Chronic Kidney Disease Screening? Undiagnosed CKD by Income and Ethnicity, NHANES** (MS-2026-017).

Author: Mowafaq Salem Alzboon, College of Applied Medical Sciences, Amman Arab University, Jordan (m.alzboon@aau.edu.jo).

## Contents
- `code/` — the analysis code that produced the results.
- `results/tables/` — the frozen result tables reported in the paper (aggregated numbers only; no individual-level records).
- `SHA256SUMS.json` — SHA-256 fingerprint of every file in this repository.

## Data
CDC National Health and Nutrition Examination Survey (NHANES) public files. The source data are public and are not redistributed here; the code reads them from their public sources.

## How the analysis was run
PART 1 — The analysis that ran (Kaggle notebook ckd-unaware-017, version 1, 19/12/2026, CPU, 1 minute; frozen in 03_results/packages/sha256.json)

- Code: ckd_unaware.py (SHA-256 03bf45e4…, byte-identical on Kaggle and locally; uploaded to Kaggle as a private dataset and copied into the run). The NHANES files were read directly from the CDC site during the run.
- Data: public CDC NHANES files, five cycles: 2011-2012, 2013-2014, 2015-2016, 2017-March 2020 (pre-pandemic) and 2021-2023. No cycle was left out. Flow by cycle in T0_flow: adults aged 20 or more, not pregnant, with serum creatinine and urine albumin-to-creatinine ratio (UACR); 27,956 adults analysed.
- CKD markers (laboratory, one measurement): eGFR below 60 mL/min/1.73 m2 by the race-free CKD-EPI 2021 creatinine equation, or UACR 30 mg/g or more. NHANES has a single measurement, so persistence over three months (the clinical definition) cannot be checked; the paper must call these "CKD markers" or "laboratory evidence of CKD", not diagnosed CKD.
- Awareness: KIQ022 = 1 ("ever told by a doctor or other health professional you had weak or failing kidneys"); unaware = CKD markers and not 1. The question wording ("weak or failing kidneys") is known to under-capture awareness of early CKD; say so.
- Groups: family income-to-poverty ratio (below 1.3 low; 1.3 to below 3.5 middle; 3.5 or more high; not reported); race and ethnicity from RIDRETH3 (Mexican American, other Hispanic, non-Hispanic White, Black, Asian, other or multiple).
- Weights and variance: MEC weight of each cycle times its years over the total years; Taylor linearisation with strata and PSUs nested in cycle; subgroup shares as domain estimates; differences against the reference group with their linearisation standard errors (T2).
- H1 and H2 adjusted (T3): survey-weighted logistic regression of unawareness among adults with CKD markers, adjusted for age group, sex, education, insurance, routine place of care, diabetes, hypertension, eGFR stage, albuminuria stage and cycle; cluster-robust standard errors by PSU (statsmodels GLM with frequency weights: an approximation of the full design-based variance; state it); predictive margins by group (T3b).
- H3 (T4): share of adults with CKD markers covered by a targeted screening rule (diabetes by report or HbA1c 6.5 percent or more; or hypertension by report or measured 140/90 or more; or age 60 or more; or self-reported cardiovascular disease), by group, also among the unaware.
- Stages (T5): KDIGO-style eGFR (G) and albuminuria (A) categories among the unaware, and unawareness within each stage.
- Exploratory (T6): a questionnaire-only gradient-boosting model of CKD markers (age, sex, education, insurance, place of care, diabetes, hypertension, cardiovascular disease, BMI, smoking), 5-fold cross-fitting by PSU, threshold at 80 percent weighted sensitivity overall; miss rate (false-negative rate) by group with PSU bootstrap intervals within strata (200 replicates, no refit).
- Sensitivity (S1): eGFR below 60 only; UACR 30 or more only; 2011-2020 only. By cycle (S2).

- NOT done: repeat measurement of kidney markers; linkage to medical records; any analysis by sex or age as a primary aim; any model refit inside the bootstrap. The paper must not describe these as done.

## License
Code: MIT License. Result tables: CC BY 4.0.

## Citation
Please cite the article (details will be added on publication) and this repository's DOI.
