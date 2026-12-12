# Credit Default Risk Prediction

Bisma Nawaz (23F-0844) and Aima Rashid (23F-0830)

This project compares six classifiers for recorded payment difficulties (TARGET = 1) using the course-provided Home Credit application tables. It includes training-only exploratory analysis, a reproducible model comparison, and probability predictions for the unlabeled applications.

## Reproduce the project

1. Use Python 3.11. Create a virtual environment and install the pinned requirements.

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Download the course archive from Google Classroom. Place the three original CSVs directly in `data/`. Keep the original filenames.

   | File | Rows | Columns |
   |---|---:|---:|
   | application_train.csv | 307,511 | 122 |
   | application_test.csv | 48,744 | 121 |
   | HomeCredit_columns_description.csv | 219 | 5 |

3. Run from the repository root.

   ```powershell
   .\.venv\Scripts\python.exe -m src.train
   .\.venv\Scripts\python.exe -m src.reporting
   .\.venv\Scripts\python.exe -m notebook ds.ipynb
   ```

   On macOS or Linux, use `.venv/bin/python` for the same commands. The notebook reads the saved experiment and figures. Set `REBUILD = True` in the cleaning section to run training from the notebook.

## Experimental design

- Split labeled applications into 60% training, 20% validation and 20% holdout with seed 42. Stratification keeps the rare class proportions similar across partitions.
- Use the full training partition for EDA. The default run fits each model on up to 50,000 stratified rows from the respective fold or final training set to limit memory and runtime. All validation, CV scoring, holdout and inference rows are scored. Use `python -m src.train --fit-rows 0` to fit on every available training row, then regenerate the report and slides.
- Fit all learned preprocessing inside the training fold. Log transforms and engineered ratios depend on each individual application. Application ID and TARGET are excluded from all model inputs.
- Compare weak-penalty, ridge and lasso logistic regression with a decision tree, random forest, and histogram gradient boosting. Use a separate OLS diagnostic to study the limits of linear regression for binary outcomes.
- Choose the model by mean five-fold CV ROC-AUC. Choose thresholds by validation F1 and report both 0.50 and the chosen threshold on the labeled holdout. Precision answers how many flagged applicants had payment difficulties. Recall answers how many applicants with payment difficulties were flagged.

## Files

| Location | Contents |
|---|---|
| ds.ipynb | Eleven sections, from the project introduction through final predictions |
| src/preprocessing.py | Schema validation, deterministic features, and fit-time encoders |
| src/train.py | Split, cross-validation, model fitting, analysis, and prediction |
| src/evaluation.py | Training-only exploratory analysis, statistical tests, and holdout metrics |
| src/reporting.py | Builds the consolidated PDF and editable viva presentation |
| outputs/leaderboard.csv | Exact configurations, CV AUC mean and SD, holdout metrics and thresholds |
| outputs/metrics.json | Detailed experimental results including fold scores and confusion matrices |
| outputs/predictions.csv | Application ID and class-1 probability in inference table order |
| outputs/figures/ | EDA, diagnostics, evaluation, and interpretation plots |
| report/ | Final report and viva slides |

Training also writes cleaned datasets and a fitted model bundle. Cleaned CSVs contain deterministic cleaning and engineered features. Fitted imputation, encoding, and scaling remain in the model bundle. Raw source files and generated cleaned datasets are ignored by Git. Holdout-level diagnostics contain application IDs and are intended for local review. Confirm course distribution rules before uploading artifacts and submit through Google Classroom.

## Final leaderboard

These scores are from the packaged run.

| Model | CV ROC-AUC (mean +/- SD) | Holdout ROC-AUC | Holdout tuned F1 |
|---|---:|---:|---:|
| Histogram gradient boosting | 0.7494 +/- 0.0061 | 0.7511 | 0.3015 |
| Lasso logistic | 0.7481 +/- 0.0033 | 0.7492 | 0.2951 |
| Ridge logistic | 0.7473 +/- 0.0028 | 0.7483 | 0.2958 |
| Weak-penalty logistic | 0.7456 +/- 0.0037 | 0.7473 | 0.2975 |
| Random forest | 0.7229 +/- 0.0030 | 0.7221 | 0.2719 |
| Decision tree | 0.7003 +/- 0.0081 | 0.7038 | 0.2651 |
