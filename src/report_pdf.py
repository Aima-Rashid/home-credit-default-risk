"""Write the consolidated project report (reports/final_report.pdf) as a portrait A4 document."""
from datetime import date

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

TITLE = "Credit Default Risk Prediction"
MEMBERS = [("Bisma Nawaz", "23F-0844"), ("Aima Rashid", "23F-0830")]
INSTRUCTORS = "Dr. Rabia Maqsood, Mrs. Faryal Saud"
REPO = "https://github.com/Aima-Rashid/home-credit-default-risk"
WORK = [
    ("Phase 1", "Data cleaning", "Bisma Nawaz",
     "Loading and shape checks, missing-value analysis, DAYS_EMPLOYED anomaly, outliers, stratified split, cleaned datasets"),
    ("Phase 2", "EDA and statistical testing", "Bisma Nawaz",
     "Class imbalance, distributions, default-rate charts, correlation audit, chi-square and Welch tests"),
    ("Phase 3", "Feature engineering and encoding", "Bisma Nawaz",
     "Six ratio features, ColumnTransformer pipeline, frequency encoding, class weighting"),
    ("Phase 4", "Classification modeling", "Aima Rashid",
     "OLS experiment, logistic regression suite, decision tree, random forest, gradient boosting, cross-validation"),
    ("Phase 5", "Evaluation and explainability", "Aima Rashid",
     "Leaderboard, threshold tuning, ROC and PR curves, odds ratios, permutation importance, error analysis"),
    ("Phase 6", "Documentation", "Aima Rashid",
     "GitHub repository, README, this report, viva slides and dashboard"),
]

INK = colors.HexColor("#1b1b1b")
RULE = colors.HexColor("#9a9a9a")
SHADE = colors.HexColor("#f1f1f1")

BODY = ParagraphStyle("body", fontName="Times-Roman", fontSize=11, leading=15.5, alignment=TA_JUSTIFY,
                      spaceAfter=7, textColor=INK)
H1 = ParagraphStyle("h1", fontName="Times-Bold", fontSize=15, leading=19, spaceBefore=14, spaceAfter=8, textColor=INK)
H2 = ParagraphStyle("h2", fontName="Times-Bold", fontSize=12, leading=15, spaceBefore=9, spaceAfter=4, textColor=INK)
CAPTION = ParagraphStyle("caption", parent=BODY, fontSize=9.5, leading=12, alignment=TA_CENTER,
                         fontName="Times-Italic", spaceBefore=3, spaceAfter=12)
CELL = ParagraphStyle("cell", fontName="Times-Roman", fontSize=9, leading=11, textColor=INK)
CELL_BOLD = ParagraphStyle("cellbold", parent=CELL, fontName="Times-Bold")
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=16, bulletIndent=4, spaceAfter=3)
CENTER = ParagraphStyle("center", parent=BODY, alignment=TA_CENTER)


class Report(BaseDocTemplate):
    def __init__(self, path, **kw):
        super().__init__(path, pagesize=A4, leftMargin=2.5*cm, rightMargin=2.5*cm, topMargin=2.4*cm,
                         bottomMargin=2.2*cm, title=TITLE, author=" and ".join(n for n, _ in MEMBERS), **kw)
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="body")
        self.addPageTemplates([PageTemplate("cover", [frame]), PageTemplate("main", [frame], onPage=self.decorate)])

    def decorate(self, canvas, doc):
        canvas.saveState()
        canvas.setFont("Times-Italic", 9)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(self.leftMargin, A4[1] - 1.5*cm, TITLE)
        canvas.drawRightString(A4[0] - self.rightMargin, A4[1] - 1.5*cm, "Data Science, Fall 2026")
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.4)
        canvas.line(self.leftMargin, A4[1] - 1.65*cm, A4[0] - self.rightMargin, A4[1] - 1.65*cm)
        canvas.setFont("Times-Roman", 10)
        canvas.drawCentredString(A4[0] / 2, 1.2*cm, str(doc.page))
        canvas.restoreState()

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name in ("h1", "h2"):
            level = 0 if flowable.style.name == "h1" else 1
            self.notify("TOCEntry", (level, flowable.getPlainText(), self.page))


def p(text, style=BODY):
    return Paragraph(text, style)


def figure(path, caption, width=15.5*cm, max_height=9.5*cm):
    reader = ImageReader(str(path))
    w, h = reader.getSize()
    scale = min(width / w, max_height / h)
    return KeepTogether([Spacer(1, 4), Image(str(path), w*scale, h*scale), p(caption, CAPTION)])


def table(rows, widths, caption, header=True, align_right_from=None):
    data = [[p(str(c), CELL_BOLD if header and i == 0 else CELL) for c in row] for i, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="CENTER")
    style = [("LINEABOVE", (0, 0), (-1, 0), 0.9, INK), ("LINEBELOW", (0, -1), (-1, -1), 0.9, INK),
             ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("LINEBELOW", (0, 0), (-1, 0), 0.5, INK))
    t.setStyle(TableStyle(style))
    return KeepTogether([p(caption, ParagraphStyle("tcap", parent=CAPTION, spaceBefore=6, spaceAfter=4)), t, Spacer(1, 10)])


def pct(x, digits=1):
    return f"{x*100:.{digits}f}%"


def build(path, metrics, leaderboard, figures):
    eda, ols, info, split = metrics["eda"], metrics["ols"], metrics["interpretation"], metrics["split_rows"]
    winner = metrics["selected_model"]
    test = metrics["models"][winner]["test"]
    tuned, default = test["tuned"], test["default"]
    (tn, fp), (fn, tp) = tuned["confusion_matrix"]
    edu = eda["education_default_rates"]
    neg = list(eda["top_negative_correlations"].items())
    pos = list(eda["top_positive_correlations"].items())
    chi, welch = eda["education_chi_squared"], eda["age_welch_test"]
    inc, cred = eda["outliers"]["AMT_INCOME_TOTAL"], eda["outliers"]["AMT_CREDIT"]
    ext = eda["ext_source_3_missing_by_income_type"]
    best_lr = info["best_logistic"]
    lr_row = leaderboard[leaderboard["model"].eq(best_lr)].iloc[0]
    rf_row = leaderboard[leaderboard["model"].eq("Random forest")].iloc[0]
    dt_row = leaderboard[leaderboard["model"].eq("Decision tree")].iloc[0]
    top_imp = info["leading_importances"]
    odds = info["leading_odds_ratios"]
    n_flag = tp + fp
    f = figures

    s = []
    # ---------- cover ----------
    s += [Spacer(1, 2.2*cm),
          p("National University of Computer and Emerging Sciences", ParagraphStyle("u", parent=CENTER, fontName="Times-Bold", fontSize=15, leading=20)),
          p("Department of Computer Science", ParagraphStyle("d", parent=CENTER, fontSize=12.5, leading=17)),
          Spacer(1, 2.6*cm),
          p("Data Science: Course Project Report", ParagraphStyle("c", parent=CENTER, fontName="Times-Italic", fontSize=13)),
          Spacer(1, 0.4*cm),
          p(TITLE, ParagraphStyle("t", parent=CENTER, fontName="Times-Bold", fontSize=24, leading=30)),
          Spacer(1, 0.3*cm),
          p("Predicting payment difficulties on the Home Credit Default Risk dataset", ParagraphStyle("st", parent=CENTER, fontSize=12.5)),
          Spacer(1, 3.2*cm),
          p("<b>Submitted by</b>", CENTER)]
    s += [p(f"{name} ({roll})", CENTER) for name, roll in MEMBERS]
    s += [Spacer(1, 0.8*cm), p("<b>Course instructors</b>", CENTER), p(INSTRUCTORS, CENTER),
          Spacer(1, 0.8*cm), p("<b>GitHub repository</b>", CENTER),
          p(f'<link href="{REPO}" color="#1a4f8b"><u>{REPO}</u></link>', CENTER),
          Spacer(1, 0.8*cm), p("Fall 2026", CENTER), p(date.today().strftime("%B %Y"), CENTER),
          NextPageTemplate("main"), PageBreak()]

    # ---------- work distribution ----------
    s += [p("Work Distribution", H1),
          p("We split the project roughly in half. Bisma Nawaz handled the first three phases, everything from "
            "loading the raw files up to the finished feature pipeline. Aima Rashid took over from there and did the "
            "modeling, the evaluation and the write-up. We still went through each other's notebooks before submission, "
            "so both of us can explain any part of the pipeline in the viva.")]
    rows = [["Phase", "Part of the project", "Responsible", "What it covered"]] + [list(r) for r in WORK]
    s += [table(rows, [1.6*cm, 3.6*cm, 2.6*cm, 8.2*cm], "Table 1. Work distribution between the group members.")]

    # ---------- contents ----------
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("toc0", fontName="Times-Bold", fontSize=11, leading=16, leftIndent=0),
                       ParagraphStyle("toc1", fontName="Times-Roman", fontSize=10.5, leading=14, leftIndent=16)]
    s += [PageBreak(), p("Contents", ParagraphStyle("contents", parent=H1)), Spacer(1, 4), toc, PageBreak()]

    # ---------- abstract ----------
    s += [p("Abstract", H1),
          p(f"Lenders often have to judge applicants who have little or no credit history. In this project we built a "
            f"classification pipeline that estimates how likely a Home Credit applicant is to run into payment "
            f"difficulties (TARGET = 1). We cleaned and explored the {metrics['train_shape'][0]:,} labelled applications, "
            f"engineered six financial ratios, and compared six classifiers using five-fold stratified cross-validation, "
            f"keeping every fitted step inside the training folds to avoid leakage. Histogram gradient boosting came out on "
            f"top with a held-out ROC-AUC of {test['roc_auc']:.3f}, only slightly ahead of {best_lr.lower()} regression "
            f"({lr_row['test_roc_auc']:.3f}). Because only about {pct(eda['default_rate'], 0)} of applicants default, the "
            f"default 0.50 threshold catches almost nobody; tuning the threshold on validation data raised recall for the "
            f"risky class from {pct(default['recall'])} to {pct(tuned['recall'])}. The external credit scores were by far the "
            f"strongest predictors.")]

    # ---------- 1 introduction ----------
    s += [p("1. Introduction", H1),
          p("When a bank approves a risky borrower it loses money, and when it turns away a reliable one it loses a "
            "customer. The trade-off is hardest for people with thin credit files, which is exactly the group the Home "
            "Credit data describes. Our task was to predict, for each loan application, whether the client would have "
            "difficulty repaying (TARGET = 1) or would repay on time (TARGET = 0)."),
          p("The project followed six phases: data cleaning, exploratory analysis, feature engineering, modeling, "
            "evaluation and documentation. One rule shaped the whole design. Nothing that is learned from data "
            "(an imputation value, an encoding, a scaler, a threshold) is allowed to see the validation or test rows "
            "before it is used on them. Each phase lives in its own notebook in the <i>notebooks/</i> folder of our "
            f"GitHub repository (<link href=\"{REPO}\" color=\"#1a4f8b\"><u>{REPO}</u></link>), and the shared code sits in <i>src/</i>.")]

    # ---------- 2 data and cleaning ----------
    s += [p("2. Data and Cleaning", H1),
          p("2.1 The files we received", H2),
          p("We downloaded the three files from Google Classroom and checked their shapes against the project brief "
            "before doing anything else. Both application tables matched (Table 2). We also confirmed that application "
            "IDs are unique and that no ID appears in both the training and the test table.")]
    rows = [["File", "Rows", "Columns", "Role"],
            ["application_train.csv", f"{metrics['train_shape'][0]:,}", metrics["train_shape"][1], "Labelled data for training, CV and testing"],
            ["application_test.csv", f"{metrics['inference_shape'][0]:,}", metrics["inference_shape"][1], "Unlabelled applications we score at the end"],
            ["HomeCredit_columns_description.csv", f"{metrics['dictionary_shape'][0]:,}", metrics["dictionary_shape"][1], "Data dictionary"]]
    s += [table(rows, [5.6*cm, 1.8*cm, 1.9*cm, 6.7*cm], "Table 2. Dataset files and their shapes.")]
    s += [p("2.2 Splitting first", H2),
          p(f"The very first thing we did with the labelled table was split it, stratified on TARGET with a fixed seed: "
            f"60% for training ({split['training']:,} rows), 20% for validation ({split['validation']:,}) and 20% as a "
            f"held-out test set ({split['holdout']:,}). Stratifying keeps the default rate almost identical in all three "
            f"parts. The validation set is only used to pick decision thresholds, and the test set is touched once, at the "
            f"very end. All of the exploratory statistics below come from the training part only."),
          p("2.3 Missing values", H2),
          p("Sixty-seven of the 122 columns have at least some missing values, and the pattern is far from random. "
            "Most of the heavily incomplete columns describe the applicant's building (the <i>_AVG</i>, <i>_MODE</i> "
            "and <i>_MEDI</i> groups), and they tend to be missing together, which suggests the information was simply "
            "not collected for some kinds of applications. We treated these as missing at random (MAR): the gaps "
            "depend on other things we can observe. Supporting this, whether EXT_SOURCE_3 is missing changes a lot with "
            f"income type, from {pct(ext['State servant'], 0)} for state servants to {pct(ext['Unemployed'], 0)} for the "
            f"unemployed (chi-square = {eda['ext_source_missingness_chi_square']['statistic']:.0f}, "
            f"p &lt; 0.001)."),
          p(f"Some gaps are structural. OWN_CAR_AGE is missing for {pct(eda['car_age_missing_by_car_ownership']['N'], 0)} of "
            f"applicants who do not own a car, and for almost none of the owners, so here a missing value just means "
            f"\"no car\". We cannot prove that any column is missing completely at random (MCAR), so we kept that "
            f"label as a hypothesis rather than an assumption."),
          p("Our rule was to drop a column only if more than 70% of it was missing in the training fold, and to impute "
            "everything else. The most incomplete column in our training split came in just under that line, so in the "
            "end no column was dropped. We think that is reasonable: the building columns are 40 to 70% empty, but the "
            "fact that they are empty is itself informative. Numeric gaps were filled with the training median, which "
            "is not pulled around by the long tails, and every imputed column got a 0/1 indicator so the models can still "
            "see where a value was missing. Missing categories were given their own level."),
          figure(f/"missingness.png", "Figure 1. The thirty most incomplete columns in the training split, with the 70% drop threshold.", max_height=10*cm),
          p("2.4 Anomalies", H2),
          p(f"DAYS_EMPLOYED contains the value 365,243 in {eda['employment_sentinel_count']:,} training rows, which would "
            f"mean about a thousand years in the same job. It is clearly a placeholder, and almost every one of these rows "
            f"belongs to a pensioner. We moved the information into a new flag, DAYS_EMPLOYED_ANOM, and replaced the placeholder "
            f"with a missing value. The flag turned out to matter, because applicants with the placeholder default "
            f"noticeably less often than the rest (about 5.4% against 8.7%). We also turned the negative day counts into positive quantities "
            f"(age and years employed in years, and the ID publication date in days). CODE_GENDER has a single "
            f"\"XNA\" entry in the training split, which we treated as unknown."),
          p("2.5 Outliers", H2),
          p(f"Income has an extremely long right tail. Half of applicants earn between {inc['q1']:,.0f} and "
            f"{inc['q3']:,.0f}, the 99th percentile is about {inc['p99']:,.0f}, and the maximum is {inc['max']:,.0f}. The "
            f"IQR rule flags {inc['outside_iqr_fences']:,} income values and {cred['outside_iqr_fences']:,} credit amounts "
            f"in the training split. Deleting these applicants would throw away real customers, so we kept them and "
            f"applied log1p to both columns, which pulls the tail in. Inside the pipeline we also use a robust scaler "
            f"and clip the scaled values, so a handful of extreme points cannot dominate the linear models.")]

    # ---------- 3 EDA ----------
    s += [p("3. Exploratory Data Analysis", H1),
          p("3.1 How imbalanced is the target?", H2),
          p(f"Only {pct(eda['default_rate'], 2)} of training applicants have TARGET = 1. That makes accuracy a "
            f"misleading score. Write the share of defaulters as π. A model that predicts 0 for everyone gets "
            f"TP = 0 and TN = (1 − π)N, so its accuracy is (TP + TN)/N = 1 − π = {pct(eda['majority_accuracy'], 1)}. "
            f"Its recall for the class we actually care about is TP/(TP + FN) = 0. A model can therefore look excellent on "
            f"accuracy while being useless, which is why we used ROC-AUC as our main metric and reported precision, "
            f"recall and F1 for class 1 alongside it."),
          figure(f/"target.png", "Figure 2. Class balance in the training split.", width=10*cm, max_height=6*cm),
          p("3.2 Distributions and risk profiles", H2),
          p(f"The external scores (EXT_SOURCE_1 to 3) separate the two classes better than anything else in the table. "
            f"Defaulters are concentrated at the low end of each score (Figure 4). Age shows a smaller but consistent "
            f"effect: people who struggled to repay were on average {welch['mean_age_label_0'] - welch['mean_age_label_1']:.1f} "
            f"years younger. After the log transform, credit amount looks roughly symmetric."),
          figure(f/"distributions.png", "Figure 3. Distributions of age, log credit amount and EXT_SOURCE_2.", max_height=5.5*cm),
          figure(f/"kde_by_target.png", "Figure 4. Density of three key features, split by TARGET.", max_height=5.5*cm),
          p(f"Default rates also differ across categories. With education, the rate falls steadily from "
            f"{pct(edu['Lower secondary'])} for lower secondary to {pct(edu['Higher education'])} for higher education "
            f"(Figure 5). The academic-degree group has the lowest rate of all, {pct(edu['Academic degree'])}, but it is "
            f"also tiny, which is why we print the sample size next to every bar."),
          figure(f/"default_rates.png", "Figure 5. Observed default rate by education level, with group sizes.", max_height=6*cm),
          p("3.3 Correlations and multicollinearity", H2),
          p(f"Table 3 lists the features most correlated with TARGET. The negative side is dominated by the external "
            f"scores, led by {neg[0][0]} (r = {neg[0][1]:.3f}). The strongest positive correlation belongs to one of our "
            f"own features, {pos[0][0]} (r = {pos[0][1]:.3f}). Every one of these correlations is small, which tells us "
            f"no single column can do the job on its own. We also found 64 pairs of features with |r| above 0.9, almost "
            f"all of them inside the building-information block, where the average, mode and median versions of the same "
            f"measurement are near copies of each other. That redundancy is the main reason we tried ridge and lasso.")]
    rows = [["Most negative", "r", "Most positive", "r"]] + [
        [neg[i][0], f"{neg[i][1]:.3f}", pos[i][0], f"{pos[i][1]:.3f}"] for i in range(5)]
    s += [table(rows, [5*cm, 2*cm, 6.4*cm, 2*cm], "Table 3. Features with the strongest Pearson correlation with TARGET (training split)."),
          figure(f/"correlations.png", "Figure 6. Correlations among the ten features most associated with TARGET.", width=12.5*cm, max_height=10*cm),
          p("3.4 Statistical tests", H2),
          p(f"A chi-square test confirms that education and default are associated (χ² = {chi['statistic']:.1f}, "
            f"p &lt; 0.001), but Cramér's V is only {chi['cramers_v']:.3f}, so the association is weak. Welch's t-test on age, "
            f"which does not assume equal variances, gives t = {welch['statistic']:.1f} with p &lt; 0.001. With nearly 185,000 "
            f"rows almost any difference will come out significant, so we paid more attention to effect sizes than to "
            f"p-values. Neither test says anything about cause.")]

    # ---------- 4 features ----------
    s += [p("4. Feature Engineering and Encoding", H1),
          p("4.1 New features", H2),
          p("We added six ratios that a loan officer would probably look at anyway (Table 4). Each one is calculated "
            "within a single row, so it cannot leak information between applicants. Where the denominator was missing "
            "or zero, the ratio was left missing instead of being set to infinity.")]
    rows = [["Feature", "Definition", "Why we added it"],
            ["CREDIT_TO_INCOME", "credit / income", "How large the loan is compared with what the client earns"],
            ["ANNUITY_TO_INCOME", "annuity / income", "The share of income that goes on repayments"],
            ["ANNUITY_TO_CREDIT", "annuity / credit", "Repayment speed, which is roughly the inverse of the loan term"],
            ["CREDIT_TO_GOODS", "credit / goods price", "Borrowing more than the item costs"],
            ["EMPLOYED_TO_AGE", "years employed / age", "Job stability relative to the client's age"],
            ["INCOME_PER_FAMILY_MEMBER", "income / family size", "Money available per person in the household"]]
    s += [table(rows, [4.6*cm, 3.6*cm, 7.8*cm], "Table 4. Engineered features."),
          p("Figure 7 shows how the default rate moves across the deciles of each ratio. CREDIT_TO_GOODS has the clearest "
            "pattern. When the loan is larger than the price of the goods, the default rate goes up. Short employment "
            "relative to age is also a warning sign. Two of the ratios, ANNUITY_TO_CREDIT and CREDIT_TO_GOODS, later showed "
            "up among the most important features of the final model (Section 7)."),
          figure(f/"engineered_features.png", "Figure 7. Default rate by decile of each engineered feature; the dashed line is the overall rate.", max_height=8.5*cm),
          p("4.2 Encoding and scaling", H2),
          p("All learned preprocessing is a single scikit-learn pipeline, which we refit from scratch in every "
            "cross-validation fold. The first step drops columns that are more than 70% missing. A ColumnTransformer then "
            "processes three groups of columns. Numeric columns are median-imputed with missing indicators, scaled with "
            "RobustScaler and clipped to ±12. Low-cardinality categoricals are one-hot encoded, with levels seen fewer than "
            "20 times grouped together. ORGANIZATION_TYPE and OCCUPATION_TYPE have too many levels for one-hot encoding to "
            "be sensible, so they are frequency-encoded using counts from the training fold only. The result is a matrix "
            "of 244 columns."),
          p("4.3 Handling the imbalance", H2),
          p("We did not oversample. It is easy to get wrong (oversampling before splitting copies rows into the "
            "validation data), and reweighting does the same job more simply. Ridge, lasso and the decision tree "
            "use balanced class weights, which here makes each defaulter count about eleven times as much as a non-defaulter. "
            "The random forest balances each bootstrap sample. We left the weak-penalty logistic model and gradient boosting "
            "at the natural class ratio as a comparison, and for every model we tuned the decision threshold instead of "
            "assuming 0.50.")]

    # ---------- 5 modeling ----------
    s += [p("5. Modeling", H1),
          p("5.1 Why not linear regression?", H2),
          p(f"Before fitting any classifiers we fitted ordinary least squares to the 0/1 target, mainly to show why it "
            f"doesn't work. On the validation set its predictions ran from {ols['min']:.2f} to {ols['max']:.2f}, and "
            f"{ols['below_zero']:,} of them were below zero, which is meaningless as a probability. The residuals are also "
            f"heteroscedastic. Their standard deviation rises from {ols['residual_sd_by_quintile'][0]:.2f} in the lowest "
            f"score quintile to {ols['residual_sd_by_quintile'][-1]:.2f} in the highest (Figure 8), which is what you would "
            f"expect from a Bernoulli outcome whose variance is p(1 − p). Finally, changing a single training value to an "
            f"extreme number moved one validation prediction by as much as {ols['outlier_experiment_max_absolute_score_shift']:.2f}. "
            f"Logistic regression solves the first two problems through its link function and likelihood, and "
            f"regularisation helps with the third."),
          figure(f/"ols.png", "Figure 8. OLS validation residuals (left) and residual spread by score quintile (right).", max_height=6*cm),
          p("5.2 Models compared", H2),
          p("We compared six model families, trying one or two settings for each:"),
          p("<b>Weak-penalty logistic regression</b> (C = 1000), which is effectively the plain maximum-likelihood baseline;", BULLET),
          p("<b>Ridge (L2) logistic regression</b> with C = 0.03 and C = 1, balanced weights;", BULLET),
          p("<b>Lasso (L1) logistic regression</b> with C = 0.003 and C = 0.03, balanced weights;", BULLET),
          p("<b>Decision tree</b> limited to depth 4 or 7, with at least 100 rows per leaf;", BULLET),
          p("<b>Random forest</b> with 48 trees of depth 9, balanced per bootstrap sample;", BULLET),
          p("<b>Histogram gradient boosting</b> with 15 or 31 leaves and early stopping.", BULLET),
          p(f"Each candidate was scored with five-fold stratified cross-validation on the training split, and the setting with "
            f"the best mean ROC-AUC was kept for each family. To keep the run time reasonable on a laptop, every fold fits "
            f"on a stratified sample of up to 50,000 rows, but it is always scored on all of that fold's validation rows. The final "
            f"models were refit on {metrics['final_fit_rows']:,} training rows."),
          p("5.3 What regularisation did", H2),
          p(f"Regularisation did what we expected. The L2 norm of the coefficient vector fell from "
            f"{info['weak_penalty_l2_norm']:.1f} for the weak-penalty model to {info['ridge_l2_norm']:.1f} for ridge. "
            f"Much of the size of the unpenalised coefficients comes from correlated columns cancelling each other out, and "
            f"the penalty removes that. Lasso went further and set {info['lasso_zero_count']} of the {info['coefficient_count']} "
            f"coefficients exactly to zero, and more than half of the dropped ones were redundant building-information columns. "
            f"Despite discarding two-thirds of the inputs, lasso matched the other logistic models on ROC-AUC.")]

    # ---------- 6 evaluation ----------
    lb = leaderboard
    rows = [["Model", "Setting", "CV ROC-AUC", "Test ROC-AUC", "Log-loss", "Brier"]] + [
        [r.model, r.configuration, f"{r.cv_roc_auc:.4f} ± {r.cv_std:.4f}", f"{r.test_roc_auc:.4f}", f"{r.log_loss:.4f}", f"{r.brier:.4f}"]
        for r in lb.itertuples()]
    rows2 = [["Model", "P @ 0.50", "R @ 0.50", "F1 @ 0.50", "Tuned t", "P", "R", "F1"]] + [
        [r.model, f"{r.default_precision:.3f}", f"{r.default_recall:.3f}", f"{r.default_f1:.3f}", f"{r.tuned_threshold:.3f}",
         f"{r.tuned_precision:.3f}", f"{r.tuned_recall:.3f}", f"{r.tuned_f1:.3f}"] for r in lb.itertuples()]
    s += [p("6. Evaluation", H1),
          p("6.1 Leaderboard", H2),
          p(f"Table 5 is our final leaderboard. Models are ranked by mean cross-validated ROC-AUC, and the test column is "
            f"the single evaluation on the held-out 20%. Gradient boosting wins, but not by much: the three regularised and "
            f"unregularised logistic models are all within about 0.005 of it. The random forest ({rf_row['test_roc_auc']:.3f}) "
            f"and especially the shallow decision tree ({dt_row['test_roc_auc']:.3f}) fall clearly behind. The CV and test "
            f"scores agree closely for every model, which suggests we were not overfitting the validation process."),
          table(rows, [3.9*cm, 3.9*cm, 2.8*cm, 1.9*cm, 1.75*cm, 1.75*cm], "Table 5. Model comparison (ROC-AUC from five-fold stratified CV and on the held-out test set)."),
          p("The log-loss and Brier columns need some care. The class-weighted models have much worse log-loss "
            "(around 0.59) than gradient boosting or the weak-penalty logistic model (around 0.25). This is not because they rank "
            "applicants worse. Weighting deliberately pushes their probabilities upwards, so they are no longer calibrated. If "
            "the probabilities themselves were going to be used, for pricing for example, those models would need recalibration."),
          p("6.2 Choosing a threshold", H2),
          p(f"At the usual 0.50 cut-off, the gradient boosting model flags almost nobody. Its recall for defaulters is only "
            f"{pct(default['recall'])}, because its predicted probabilities rarely go that high. We therefore picked, for each model, the "
            f"threshold that maximised F1 on the validation set, and then applied that fixed threshold to the test set (Table 6). "
            f"For gradient boosting the tuned threshold is {tuned['threshold']:.3f}. At that setting it catches "
            f"{pct(tuned['recall'])} of the defaulters, and about one in four of the applicants it flags really did default "
            f"(precision {tuned['precision']:.3f})."),
          table(rows2, [4.2*cm, 1.55*cm, 1.55*cm, 1.55*cm, 1.55*cm, 1.55*cm, 1.55*cm, 1.55*cm],
                "Table 6. Class-1 precision (P), recall (R) and F1 on the test set, at 0.50 and at the threshold tuned on validation."),
          figure(f/"roc.png", "Figure 9. ROC curves of all six models on the test set (AUC in brackets).", width=12*cm, max_height=8.5*cm),
          figure(f/"precision_recall.png", "Figure 10. Precision-recall curves on the test set; the dashed line is the default rate.", width=12*cm, max_height=8.5*cm),
          p("The ROC curves of the logistic models and gradient boosting lie almost on top of each other, while the "
            "tree baselines sit lower. The precision-recall curves (Figure 10) make it plainer how difficult the problem is. "
            "Even the best model stays below about 0.6 precision, and only at the very lowest recall levels."),
          figure(f/"confusion_matrix.png", "Figure 11. Test-set confusion matrices for the selected model at 0.50 and at the tuned threshold.", width=12*cm, max_height=6*cm),
          p(f"At the tuned threshold the confusion matrix on the test set is TN = {tn:,}, FP = {fp:,}, FN = {fn:,} and "
            f"TP = {tp:,}. In practice this means flagging {n_flag:,} of {tn+fp+fn+tp:,} applicants "
            f"({pct(n_flag/(tn+fp+fn+tp))}) for a closer look. That catches {tp:,} of the {tp+fn:,} real defaulters, at "
            f"the cost of {fp:,} false alarms. Maximising F1 weights both kinds of mistake equally. A real lender "
            f"would set the threshold from the actual cost of a missed default compared with a lost customer.")]

    # ---------- 7 interpretation ----------
    rows = [["Feature (after encoding)", "Coefficient", "Odds ratio"]] + [
        [o["feature"].replace("numeric__", "").replace("category__", ""), f"{o['coefficient']:.3f}", f"{o['odds_ratio']:.3f}"] for o in odds]
    s += [p("7. Interpretation and Error Analysis", H1),
          p("7.1 Odds ratios", H2),
          p(f"Our best logistic model was {best_lr.lower()} regression, and its largest coefficients are shown in Table 7 as "
            f"odds ratios. Because the inputs were robust-scaled, one unit corresponds roughly to moving across the "
            f"interquartile range of that feature. The external scores dominate. Moving EXT_SOURCE_1 up by one unit multiplies "
            f"the odds of default by about {odds[0]['odds_ratio']:.2f}, holding the other features fixed, so the odds are cut "
            f"by roughly three-quarters. A higher annuity-to-income ratio pushes the odds up, as does a missing "
            f"EXT_SOURCE_1, which suggests that not having that score is itself a mild warning sign. We read these as "
            f"associations that the model uses, not as causes."),
          table(rows, [8.5*cm, 3*cm, 3*cm], f"Table 7. Largest coefficients of the {best_lr.lower()} model, as odds ratios."),
          p("7.2 What the winning model relies on", H2),
          p(f"For gradient boosting we used permutation importance: shuffle one input column on a validation sample and "
            f"measure how much ROC-AUC drops. The three external scores are far ahead of everything else "
            f"({top_imp[0]['feature']} costs {top_imp[0]['mean_auc_drop']:.3f} AUC when shuffled). After them come "
            f"education and two of our engineered ratios, ANNUITY_TO_CREDIT and CREDIT_TO_GOODS. When features are "
            f"correlated they can cover for each other, so a low importance score does not always mean a feature is useless."),
          figure(f/"importance.png", "Figure 12. Permutation importance of the selected model (drop in validation ROC-AUC).", width=12.5*cm, max_height=8*cm),
          p("7.3 Where the model goes wrong", H2),
          p(f"We compared the {fn:,} missed defaulters and the {fp:,} false alarms with the correctly classified "
            f"applicants. The missed defaulters look very much like ordinary good customers. Their external scores and "
            f"ages are close to the typical repaid applicant, and the model gave most of them low probabilities. "
            f"Nothing in a single application table is likely to catch them, and the bureau and previous-application tables "
            f"that we did not use would probably help most here. The false alarms are a different group. They are younger, "
            f"have noticeably lower (or missing) external scores and shorter employment, and most of them sit only a little "
            f"above the threshold. Raising the threshold would clear many of them, but it would also miss more real "
            f"defaulters.")]

    # ---------- 8 conclusion ----------
    s += [p("8. Conclusion and Limitations", H1),
          p(f"We built a leak-free pipeline that goes from the raw Home Credit files to scored applications. Gradient "
            f"boosting gave the best ranking (test ROC-AUC {test['roc_auc']:.3f}), but a well-regularised logistic regression "
            f"came within a few thousandths of it. That model is much easier to explain to a credit committee, so in practice "
            f"we would seriously consider it. The most useful lessons for us were that accuracy says almost nothing on this "
            f"data, that the decision threshold matters as much as the choice of model, and that missingness patterns and "
            f"sentinel values carry real signal and shouldn't just be cleaned away."),
          p("The results have clear limits. The test set is a random slice of the same data, so it says nothing about "
            "how the model would hold up on future applicants. We fitted each fold on a 50,000-row sample for speed. "
            "Class weighting distorted the probabilities of several models. The model also uses features such as gender "
            "and education, which would need a proper fairness review before any real use. The obvious next steps are "
            "adding the bureau and previous-application tables, calibrating the probabilities, and choosing the threshold "
            "from actual business costs."),
          p("Reproducibility", H2),
          p(f"Everything in this report can be regenerated from our repository at "
            f"<link href=\"{REPO}\" color=\"#1a4f8b\"><u>{REPO}</u></link>. After cloning it and placing the three CSV files in "
            "<i>data/</i>, run notebooks 01 to 05 in order. Notebook 05 rebuilds the leaderboard, the figures, this PDF "
            "and the viva slides. The cleaned datasets are in <i>cleaned_data/</i>.")]

    doc = Report(str(path))
    doc.multiBuild(s)
