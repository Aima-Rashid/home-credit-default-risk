"""Generate a consolidated PDF and editable viva slides from saved results."""
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

from src.preprocessing import ROOT

TITLE = "Credit Default Risk Prediction"
MEMBERS = "Bisma Nawaz (23F-0844)  |  Aima Rashid (23F-0830)"
INK = "#172c42"
ACCENT = "#146f72"
WORK_DISTRIBUTION = [
    ("Phase 1 / Data cleaning", "Bisma Nawaz", "Shape checks, missingness, sentinel and outlier fixes, split"),
    ("Phase 2 / EDA and statistical tests", "Bisma Nawaz", "Imbalance, distributions, default rates, correlations, tests"),
    ("Phase 3 / Feature engineering", "Bisma Nawaz", "Six ratio features, ColumnTransformer, class weighting"),
    ("Phase 4 / Classification modeling", "Aima Rashid", "OLS diagnostic, logistic suite, tree ensembles, 5-fold CV"),
    ("Phase 5 / Evaluation and explainability", "Aima Rashid", "Leaderboard, thresholds, ROC/PR, odds ratios, errors"),
    ("Phase 6 / Documentation", "Aima Rashid", "Repository, README, report, slides, dashboard"),
]


def report_page(pdf, title, paragraphs=(), figures=(), table=None, col_widths=None):
    fig = plt.figure(figsize=(11.7, 8.3), facecolor="white")
    fig.text(.07, .92, title, color=INK, fontsize=25, weight="bold")
    fig.text(.07, .047, "DATA SCIENCE  /  HOME CREDIT DEFAULT RISK", color=ACCENT, fontsize=9, weight="bold")
    fig.text(.92, .047, str(pdf.get_pagecount()+1), color=ACCENT, fontsize=9)
    y = .85
    for paragraph in paragraphs:
        lines = textwrap.wrap(paragraph, width=118)
        fig.text(.07, y, "\n".join(lines), fontsize=12, va="top", color=INK, linespacing=1.38)
        y -= .029 * len(lines) + .036
    if figures:
        width = .86 / len(figures)
        for i, image in enumerate(figures):
            ax = fig.add_axes([.065+i*width, .11, width-.018, max(.20, y-.13)])
            ax.imshow(plt.imread(image))
            ax.axis("off")
    if table is not None:
        ax = fig.add_axes([.06, .15, .88, max(.22, y-.17)])
        ax.axis("off")
        displayed = ax.table(cellText=table.values, colLabels=table.columns, loc="upper center",
                             cellLoc="center", colWidths=col_widths or [.26]+[.74/(len(table.columns)-1)]*(len(table.columns)-1))
        displayed.auto_set_font_size(False)
        displayed.set_fontsize(9)
        displayed.scale(1, 1.9)
        for (row, _), cell in displayed.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor(ACCENT if row == 0 else "#eef4f5" if row % 2 else "#ffffff")
            cell.get_text().set_color("white" if row == 0 else INK)
    pdf.savefig(fig)
    plt.close(fig)


def summarize(metrics):
    winner = metrics["selected_model"]
    test = metrics["models"][winner]["test"]
    tuned = test["tuned"]
    tn, fp = tuned["confusion_matrix"][0]
    fn, tp = tuned["confusion_matrix"][1]
    return winner, test, tuned, f"TN {tn:,}, FP {fp:,}, FN {fn:,}, TP {tp:,}"


def make_pdf(output, report_dir, metrics, leaderboard):
    f = output / "figures"
    winner, test, tuned, confusion = summarize(metrics)
    eda = metrics["eda"]
    ols = metrics["ols"]
    info = metrics["interpretation"]
    split = metrics["split_rows"]
    education_rates = eda["education_default_rates"]
    top_negative = next(iter(eda["top_negative_correlations"].items()))
    top_positive = next(iter(eda["top_positive_correlations"].items()))
    auc_table = leaderboard[["model","cv_roc_auc","cv_std","test_roc_auc","log_loss","brier"]].copy()
    auc_table.columns = ["Model","CV AUC","CV SD","Test AUC","Log loss","Brier"]
    operating = leaderboard[["model", "default_precision","default_recall","default_f1",
                             "tuned_threshold","tuned_precision","tuned_recall","tuned_f1"]].copy()
    operating.columns = ["Model","P @ .50","R @ .50","F1 @ .50","Tuned t","Tuned P","Tuned R","Tuned F1"]
    for frame in (auc_table, operating):
        frame.iloc[:, 1:] = frame.iloc[:, 1:].round(4)
    selection = leaderboard[["model", "configuration"]].copy()
    selection.columns = ["Model", "Selected configuration"]
    with PdfPages(report_dir / "final_report.pdf", metadata={"Title": TITLE, "Author": MEMBERS}) as pdf:
        report_page(pdf, TITLE, [
            MEMBERS, "Home Credit Default Risk | Data Science course project",
            f"The aim is to rank applicants by the probability of recorded repayment difficulties (TARGET = 1). The selected model was {winner}, with held-out ROC-AUC {test['roc_auc']:.4f} and average precision {test['average_precision']:.4f}.",
            "Source: course-provided Home Credit application tables and data dictionary. The labeled table supports training and evaluation. The unlabeled application table is used for inference.",
        ])
        work = pd.DataFrame(WORK_DISTRIBUTION, columns=["Project part", "Responsible member", "Scope"])
        report_page(pdf, "Work distribution", [
            "Bisma Nawaz (23F-0844) was responsible for the first half of the project (Phases 1 to 3). Aima Rashid (23F-0830) was responsible for the second half (Phases 4 to 6). Both members reviewed the full pipeline.",
        ], table=work, col_widths=[.28, .16, .56])
        report_page(pdf, "1 / Data cleaning and split", [
            f"Verified {metrics['train_shape'][0]:,} labeled rows and {metrics['inference_shape'][0]:,} unlabeled rows. The labeled table contains 122 columns, including TARGET. The unlabeled table contains 121. IDs were checked for uniqueness and overlap.",
            f"Stratification preserved the class ratio across {split['training']:,} training, {split['validation']:,} validation, and {split['holdout']:,} holdout records. ID and TARGET were excluded from features. Only the training split informed the EDA. The fitting budget was applied inside each training fold and during the final fit.",
            f"The training split contained {eda['employment_sentinel_count']:,} employment sentinel values and {eda['rare_gender_xna_count']} XNA gender values. The former became null with an anomaly flag. XNA was treated as unknown. Negative age, employment and ID publication offsets became positive durations.",
            f"Dropped {len(metrics['dropped_columns'])} columns with over 70% missingness in the final training fit. That retains columns with more observed coverage. Numerical nulls were median-imputed with indicators, and categorical nulls received an explicit label.",
            f"Car age was missing for {eda['car_age_missing_by_car_ownership']['N']:.1%} of applicants marked as non-owners, supporting structural missingness. EXT_SOURCE_3 missingness varied across income types (chi-square = {eda['ext_source_missingness_chi_square']['statistic']:.1f}), consistent with a possible MAR mechanism. MCAR and MAR are hypotheses about how information becomes missing.",
        ])
        report_page(pdf, "2 / Exploratory data analysis", [
            f"Training prevalence was {eda['default_rate']:.2%}. Predicting 0 for everyone would yield {eda['majority_accuracy']:.2%} accuracy and 0% recall for class 1.",
            f"Education and default status were associated (chi-square {eda['education_chi_squared']['statistic']:.1f}, p = {eda['education_chi_squared']['p_value']:.2g}, Cramer's V = {eda['education_chi_squared']['cramers_v']:.3f}). Welch's age test gave p = {eda['age_welch_test']['p_value']:.2g}. These exploratory associations do not identify causes.",
            f"Observed default was {education_rates['Lower secondary']:.1%} in the lower-secondary group and {education_rates['Higher education']:.1%} in the higher-education group. The counts in the chart show how much data each estimate uses.",
        ], [f/"target.png", f/"default_rates.png"])
        report_page(pdf, "Distributions and correlations", [
            f"The IQR fences flagged {eda['outliers']['AMT_INCOME_TOTAL']['outside_iqr_fences']:,} income and {eda['outliers']['AMT_CREDIT']['outside_iqr_fences']:,} credit observations. Log1p compresses the right tails while keeping the observations available.",
            f"Among numeric features, {top_negative[0]} had the strongest negative Pearson correlation with TARGET (r = {top_negative[1]:.3f}), and {top_positive[0]} had the strongest positive correlation (r = {top_positive[1]:.3f}). The heatmap shows correlations among the strongest features.",
        ], [f/"distributions.png", f/"correlations.png"])
        report_page(pdf, "3 / Features, encoding and imbalance", [
            "Credit-to-income measures loan size relative to earnings. Annuity-to-income measures payment burden. Annuity-to-credit describes payments relative to principal. Credit-to-goods approximates financing intensity. Employment-to-age measures the share of life in the current employment span. Income per family member approximates available resources.",
            "Ratios with missing or nonpositive denominators become missing. Low-cardinality categoricals use one-hot encoding with rare levels grouped. Organization and occupation use training-fold frequencies. Numeric values use median imputation, robust scaling and clipping after scaling.",
            "Ridge, lasso, and decision tree used balanced class weights. The random forest balanced classes for each bootstrap sample. Weak-penalty logistic and boosting provide natural-prevalence comparisons. All preprocessing was fit separately inside five stratified CV folds.",
        ])
        report_page(pdf, "4 / Linear regression diagnostic", [
            f"OLS scores ranged from {ols['min']:.3f} to {ols['max']:.3f} on validation, with {ols['below_zero']:,} below zero and {ols['above_one']:,} above one. Residual spread varied across predicted-score quintiles.",
            f"Changing a single scaled training entry to 10,000 shifted validation predictions by {ols['outlier_experiment_mean_absolute_score_shift']:.4f} on average. Logistic regression gives bounded probabilities. L2 shrinkage stabilizes coefficients and L1 produces exact zeros.",
        ], [f/"ols.png"])
        report_page(pdf, "5 / Model leaderboard", [
            f"Model and configuration were selected by mean five-fold training ROC-AUC. The final fit used {metrics['final_fit_rows']:,} stratified training rows. The test metrics describe the reserved labeled holdout. The full configuration, fold scores and average precision are in the companion results files.",
            "Log loss penalizes confident errors. Brier score is the mean squared probability error. Both use the original model probabilities.",
        ], table=auc_table)
        report_page(pdf, "Model configurations", [
            "The logistic models use weak, L2, and L1 penalty settings. The tree depth and boosting leaf count candidates were compared by cross-validation. The complete candidate-level scores are in metrics.json.",
        ], table=selection)
        report_page(pdf, "Thresholds and class-1 performance", [
            f"Each tuned threshold maximized F1 on validation. For {winner}, the tuned threshold was {tuned['threshold']:.3f}. Holdout error counts were {confusion}.",
            "A false negative misses an applicant who had payment difficulties. A false positive flags an applicant who did not. F1 weights precision and recall equally. A lending decision would need an explicit cost policy and additional validation.",
        ], table=operating)
        report_page(pdf, "ROC and precision–recall", [
            "ROC tracks detection against false-positive rate across thresholds. Precision–recall focuses on performance for the rarer class. The horizontal precision baseline is the holdout prevalence.",
        ], [f/"roc.png", f/"precision_recall.png"])
        odds = info["leading_odds_ratios"][0]
        report_page(pdf, "Interpretation and error analysis", [
            f"{info['best_logistic']} was the highest-CV logistic model. The odds ratio for {odds['feature']} was {odds['odds_ratio']:.3f} per transformed unit, with other inputs fixed. A value above 1 means higher modeled odds. A value below 1 means lower modeled odds.",
            f"L1 set {info['lasso_zero_count']} of {info['coefficient_count']} coefficients to zero. Coefficient L2 norms were {info['ridge_l2_norm']:.3f} for ridge and {info['weak_penalty_l2_norm']:.3f} for the weak-penalty fit. When inputs are correlated, ridge penalizes large coefficients that can arise when predictors substitute for each other. Class weights also affect the observed norms.",
            "Shuffling an important feature reduces validation AUC. Correlated features may substitute for each other, and neither permutation importance nor coefficients establish causality.",
        ], [f/"importance.png", f/"confusion_matrix.png"])
        report_page(pdf, "6 / Reproduction and limitations", [
            "Run the notebooks in notebooks/ in order (01 cleaning, 02 EDA, 03 features, 04 modeling, 05 evaluation). They rebuild the split, the cleaned datasets, the models, the predictions and this report. python -m src.train runs the same pipeline as one script.",
            "Holdout performance measures a random split from the same labeled source. Future cohorts can have different applicant distributions. Class weights can shift calibration, and predictive associations involving demographic or socioeconomic variables call for fairness evaluation before any operational use.",
            "Cleaned CSVs contain deterministic row-level cleaning and engineered features. Each model's fitted imputation and encoding are saved in the model bundle. Raw data are excluded from version control.",
        ])


def make_slides(output, report_dir, metrics, leaderboard):
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt

    f = output / "figures"
    winner, test, tuned, confusion = summarize(metrics)
    eda, ols, info = (metrics[key] for key in ("eda", "ols", "interpretation"))
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.33), Inches(7.5)

    def slide(title, lines, images=()):
        page = deck.slides.add_slide(deck.slide_layouts[6])
        page.background.fill.solid()
        page.background.fill.fore_color.rgb = RGBColor.from_string("F6F9FA")
        header = page.shapes.add_textbox(Inches(.55), Inches(.35), Inches(12.2), Inches(.75))
        header.text_frame.paragraphs[0].text = title
        header.text_frame.paragraphs[0].font.size = Pt(30)
        header.text_frame.paragraphs[0].font.bold = True
        header.text_frame.paragraphs[0].font.color.rgb = RGBColor.from_string("172C42")
        body = page.shapes.add_textbox(Inches(.58), Inches(1.22), Inches(12.1), Inches(2.7 if images else 5.3))
        body.text_frame.word_wrap = True
        for i, line in enumerate(lines):
            p = body.text_frame.paragraphs[0] if i == 0 else body.text_frame.add_paragraph()
            p.text = line
            p.font.size = Pt(17 if images else 22)
            p.font.color.rgb = RGBColor.from_string("172C42")
            p.space_after = Pt(12)
        for i, image in enumerate(images):
            from PIL import Image
            with Image.open(image) as bitmap:
                ratio = bitmap.width / bitmap.height
            width = min(12.1/len(images)-.22, 4.32*ratio)
            left = .58 + i*12.1/len(images)+(12.1/len(images)-width)/2
            page.shapes.add_picture(str(image), Inches(left), Inches(2.78), width=Inches(width))
        return page

    slide(TITLE, [MEMBERS, "Home Credit Default Risk | Data Science viva", f"Best CV model: {winner}", f"Held-out ROC-AUC {test['roc_auc']:.4f}"])
    slide("What is the model predicting?", ["TARGET = 1 represents recorded repayment difficulties.", "The labeled table has 307,511 applications. The unlabeled inference table has 48,744.", f"Class 1 accounts for {eda['default_rate']:.2%} of the training split. An all-zero classifier misses every class-1 case."], [f/"target.png"])
    slide("Cleaning and leakage prevention", [f"Employment sentinel → missing plus a flag ({eda['employment_sentinel_count']:,} training rows). XNA → unknown.", "Stratified 60/20/20 split; train-fold imputation, encoding and scaling.", "Validation tuned thresholds. The holdout measured final performance."])
    slide("Which groups and features look different?", [f"Education and default rates differed (Cramer's V {eda['education_chi_squared']['cramers_v']:.3f}).", "Correlations indicate association and can expose redundant predictors."], [f/"default_rates.png", f/"correlations.png"])
    slide("Features and imbalance", ["Six ratios express affordability, collateral, payment burden and employment history.", "Median + missing flag, rare-aware one-hot, fold-fitted frequency encoding, robust scaling.", "Log transforms compress credit and income extremes. Class weighting raises the training cost of missing the minority class."])
    slide("Why move beyond OLS?", [f"Validation scores ranged from {ols['min']:.3f} to {ols['max']:.3f}.", "Residual spread changes across score bands. Logistic regression maps scores to probabilities."], [f/"ols.png"])
    slide("Five-fold comparison and holdout results", [f"{row.model}   CV AUC {row.cv_roc_auc:.4f}   |   Holdout AUC {row.test_roc_auc:.4f}" for row in leaderboard.itertuples()])
    slide("Operating threshold and errors", [f"Tuned threshold {tuned['threshold']:.3f} | precision {tuned['precision']:.3f} | recall {tuned['recall']:.3f} | F1 {tuned['f1']:.3f}", confusion], [f/"precision_recall.png", f/"confusion_matrix.png"])
    slide("What drives the predictions?", [f"Best logistic model: {info['best_logistic']}. Lasso zeroed {info['lasso_zero_count']} coefficients.", "Permutation importance measures the AUC lost when a feature is shuffled."], [f/"importance.png"])
    slide("Viva walkthrough", ["Reproduce the fixed split and show the fold-fitted preprocessing pipeline.", "Explain why threshold selection uses validation, then read the holdout confusion matrix.", "Show predictions.csv and how to interpret each applicant's probability.", "Discuss class-weight effects, fairness and performance on future cohorts."])
    notes = [
        "Introduce both students. Define the outcome and distinguish labeled holdout evaluation from scoring the unlabeled file.",
        "Explain that predicting class 0 for everyone achieves high accuracy by getting common cases right. Its class-1 recall is zero.",
        "Walk through a single fold. Learn the median from the fold's fitting rows, then use this median for every row scored by that fold.",
        "Point out confidence and sample size. Chi-square suggests an association. Education itself does not establish a causal explanation.",
        "Give a ratio example. If annuity is 20,000 and income is 100,000, the ratio is 0.20. Explain why an unknown denominator yields missing.",
        "Show out-of-range OLS scores and the changed residual spread. Explain why the logistic link bounds the predicted probability.",
        "Explain why the CV mean chooses hyperparameters and the model. The holdout is used for the reported final scores.",
        "Read one false negative and one false positive aloud. Adjusting the threshold changes both counts. F1 was tuned only on validation.",
        "Explain how to interpret an odds ratio and why correlated features can share permutation importance.",
        "Open the phase notebooks or the Credit Risk Dashboard and show the inputs, plots and predictions. Discuss which data shifts could affect future results.",
    ]
    for page, note in zip(deck.slides, notes):
        page.notes_slide.notes_text_frame.text = note
    deck.save(report_dir / "viva_presentation.pptx")


def main():
    output = ROOT / "outputs"
    report_dir, slides_dir = ROOT / "reports", ROOT / "slides"
    report_dir.mkdir(exist_ok=True)
    slides_dir.mkdir(exist_ok=True)
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    leaderboard = pd.read_csv(output / "leaderboard.csv")
    make_pdf(output, report_dir, metrics, leaderboard)
    make_slides(output, slides_dir, metrics, leaderboard)


if __name__ == "__main__":
    main()

