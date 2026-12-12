# Credit Default Risk Prediction

**Bisma Nawaz (23F-0844) and Aima Rashid (23F-0830)** · Data Science course project, FAST-NUCES, Fall 2026

A leak-free, end-to-end binary classification pipeline on the Home Credit Default Risk data that predicts whether an applicant will have payment difficulties (`TARGET = 1`). The work is in five phase notebooks. `src/` holds the reusable modules they call, and the **Credit Risk Dashboard** shows the notebooks and results in the browser.

## Work distribution

| Part | Responsible member |
|---|---|
| Phase 1: Data cleaning (`01_data_cleaning.ipynb`) | Bisma Nawaz |
| Phase 2: EDA and statistical testing (`02_eda.ipynb`) | Bisma Nawaz |
| Phase 3: Feature engineering, encoding, imbalance (`03_feature_engineering.ipynb`) | Bisma Nawaz |
| Phase 4: Classification modeling (`04_modeling.ipynb`) | Aima Rashid |
| Phase 5: Evaluation and explainability (`05_evaluation.ipynb`) | Aima Rashid |
| Phase 6: Documentation (report, slides, dashboard, repository) | Aima Rashid |

## Repository layout

| Folder | Contents |
|---|---|
| `notebooks/` | `01_data_cleaning`, `02_eda`, `03_feature_engineering`, `04_modeling`, `05_evaluation`. Run them in order. |
| `src/` | `preprocessing.py` (loading, cleaning, `ColumnTransformer`), `evaluation.py` (audits, EDA, metrics), `train.py` (split, CV, models), `reporting.py` (PDF and slides), `stages.py` |
| `cleaned_data/` | `cleaned_train.csv.gz` (cleaned features + `SK_ID_CURR`, `TARGET`, `SPLIT`) and `cleaned_test.csv.gz` |
| `outputs/` | Leaderboard, `metrics.json`, predictions, figures and interpretation tables |
| `reports/` | `final_report.pdf`, the consolidated report with the Work Distribution page |
| `slides/` | `viva_presentation.pptx` |
| `dashboard/` | `app.py`, the Credit Risk Dashboard (Streamlit) |
| `data/` | Raw CSVs from Google Classroom. **Not committed** (ignored by `.gitignore`). |

## Setup

1. Install Python 3.11, then create the environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Download the dataset** from Google Classroom and put the three original CSVs directly in `data/`, keeping their names:

   | File | Rows | Columns |
   |---|---:|---:|
   | application_train.csv | 307,511 | 122 |
   | application_test.csv | 48,744 | 121 |
   | HomeCredit_columns_description.csv | 219 | 5 |

3. Run the notebooks in order (Jupyter: *Run All* in each):

   ```powershell
   .\.venv\Scripts\python.exe -m jupyter notebook notebooks
   ```

   Or execute all five from the command line:

   ```powershell
   Get-ChildItem notebooks\0[1-5]*.ipynb | ForEach-Object { .\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace $_.FullName --ExecutePreprocessor.timeout=-1 }
   ```

   `04_modeling` takes about 10 to 20 minutes. `05_evaluation` also regenerates `reports/final_report.pdf` and `slides/viva_presentation.pptx`. As a single script, `python -m src.train` followed by `python -m src.reporting` runs the same pipeline.

4. Open the **Credit Risk Dashboard**:

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
   ```

   It has three tabs: **Overview** (KPIs, leaderboard, key figures), **Notebook** (renders any project notebook, or one you upload, with its text, tables and charts) and **Predictions** (probability distribution, threshold slider, ID lookup).

## Experimental design

- **Split first:** stratified 60% training / 20% validation / 20% holdout (seed 42), made before any imputer, encoder, scaler or model is fitted. EDA uses the training split only.
- **Cleaning:** `DAYS_EMPLOYED = 365243` becomes NaN with a `DAYS_EMPLOYED_ANOM` flag. Negative day counts become positive years or days, `XNA` gender becomes missing, and income and credit get `log1p`. Columns with more than 70% missing values are dropped in-fold, and the rest are median-imputed with missing indicators.
- **Features:** six ratios: credit/income, annuity/income, annuity/credit, credit/goods, employed/age, income per family member.
- **Pipeline:** `ColumnTransformer` with one-hot encoding (low cardinality), in-fold frequency encoding (`ORGANIZATION_TYPE`, `OCCUPATION_TYPE`) and `RobustScaler`. It is refitted inside every CV fold.
- **Imbalance:** balanced class weights for ridge, lasso, the decision tree and the random forest, plus a threshold tuned on validation (no resampling).
- **Models:** an OLS diagnostic, weak-penalty / ridge / lasso logistic regression, a decision tree, a random forest and histogram gradient boosting. Each fold fits on up to 50,000 stratified rows (`--fit-rows 0` uses all rows).
- **Selection:** mean 5-fold stratified CV ROC-AUC. Thresholds maximize validation F1, and all final scores come from the untouched holdout.

## Final leaderboard

| Model | Configuration | CV ROC-AUC (mean ± SD) | Holdout ROC-AUC | Log-loss | Brier | F1 @ 0.50 | Tuned threshold | Tuned P / R / F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Histogram gradient boosting | leaves=15, early stopping | 0.7490 ± 0.0040 | 0.7526 | 0.2477 | 0.0681 | 0.0291 | 0.147 | 0.242 / 0.412 / 0.305 |
| Lasso logistic | C=0.03, balanced | 0.7478 ± 0.0034 | 0.7510 | 0.5931 | 0.2035 | 0.2608 | 0.638 | 0.221 / 0.447 / 0.296 |
| Ridge logistic | C=0.03, balanced | 0.7467 ± 0.0032 | 0.7505 | 0.5913 | 0.2028 | 0.2610 | 0.636 | 0.217 / 0.455 / 0.294 |
| Weak-penalty logistic | C=1000 | 0.7441 ± 0.0037 | 0.7479 | 0.2494 | 0.0684 | 0.0302 | 0.142 | 0.226 / 0.432 / 0.297 |
| Random forest | 48 trees, depth=9, balanced_subsample | 0.7240 ± 0.0039 | 0.7289 | 0.5464 | 0.1805 | 0.2707 | 0.535 | 0.206 / 0.412 / 0.275 |
| Decision tree | depth=4, balanced | 0.6986 ± 0.0050 | 0.6930 | 0.6246 | 0.2173 | 0.2376 | 0.623 | 0.169 / 0.508 / 0.254 |

The model was selected by CV ROC-AUC, and all holdout scores come from the untouched 20% test split. Full details are in `outputs/leaderboard.csv` and `outputs/metrics.json`.
