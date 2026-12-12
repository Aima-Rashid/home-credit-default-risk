"""Generate the consolidated PDF report and editable viva slides from saved results."""
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

from src.preprocessing import ROOT
from src.report_pdf import build as build_report

TITLE = "Credit Default Risk Prediction"
MEMBERS = "Bisma Nawaz (23F-0844)  |  Aima Rashid (23F-0830)"
INK = "#172c42"
ACCENT = "#146f72"


def summarize(metrics):
    winner = metrics["selected_model"]
    test = metrics["models"][winner]["test"]
    tuned = test["tuned"]
    tn, fp = tuned["confusion_matrix"][0]
    fn, tp = tuned["confusion_matrix"][1]
    return winner, test, tuned, f"TN {tn:,}, FP {fp:,}, FN {fn:,}, TP {tp:,}"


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
    build_report(report_dir / "final_report.pdf", metrics, leaderboard, output / "figures")
    make_slides(output, slides_dir, metrics, leaderboard)


if __name__ == "__main__":
    main()

