"""Training-only EDA and holdout evaluation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def audit(raw, clean, y, dictionary, output, figures):
    descriptions = dictionary.drop_duplicates("Row").set_index("Row")["Description"]
    missing = raw.isna().mean().mul(100).sort_values(ascending=False).rename("missing_pct").to_frame()
    missing["description"] = descriptions.reindex(missing.index)
    # Patterns support hypotheses about missingness. A missing value mechanism is not identified from observational data alone.
    missing["mechanism_hypothesis"] = "Undetermined; MCAR is possible but requires evidence"
    missing.loc[missing.index.str.contains("AVG|MEDI|MODE|AMT_REQ_CREDIT_BUREAU"), "mechanism_hypothesis"] = "Possible MAR: missingness may depend on observed customer or bureau information"
    missing.loc[["OWN_CAR_AGE", "DAYS_EMPLOYED"], "mechanism_hypothesis"] = "Inspect structural absence or sentinel using explicit flags"
    missing.to_csv(output / "missingness.csv")
    null_by_car = raw.groupby("FLAG_OWN_CAR")["OWN_CAR_AGE"].agg(lambda x: x.isna().mean()).to_dict()
    missing_income = raw["EXT_SOURCE_3"].isna()
    ext_by_income = missing_income.groupby(raw["NAME_INCOME_TYPE"]).mean().to_dict()
    ext_table = pd.crosstab(raw["NAME_INCOME_TYPE"], missing_income)
    ext_test = stats.chi2_contingency(ext_table)
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 3.3))
    sns.barplot(x=["0", "1"], y=counts, hue=["0", "1"], legend=False, ax=ax)
    ax.bar_label(ax.containers[0], padding=3)
    ax.bar_label(ax.containers[1], padding=3)
    ax.set(title="Payment difficulties are uncommon", ylabel="Training applications", xlabel="TARGET")
    save(fig, figures / "target.png")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, column in zip(axes, ["AGE_YEARS", "AMT_CREDIT_LOG1P", "EXT_SOURCE_2"]):
        sns.histplot(clean[column], bins=30, ax=ax, color="#286b8b")
        ax.set_title(column)
    save(fig, figures / "distributions.png")

    groups = (pd.DataFrame({"NAME_EDUCATION_TYPE": raw["NAME_EDUCATION_TYPE"], "default": y}).groupby("NAME_EDUCATION_TYPE")["default"]
              .agg(["mean", "size"]).sort_values("mean"))
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.barh(groups.index, groups["mean"], color="#286b8b")
    ax.bar_label(ax.containers[0], [f"{rate:.1%} (n={n:,})" for rate, n in groups.itertuples(index=False)], padding=4)
    ax.set(xlim=(0, groups["mean"].max() * 1.55), xlabel="Observed default rate", title="Default rate by education")
    save(fig, figures / "default_rates.png")

    numeric = clean.select_dtypes(include="number")
    ranked = numeric.corrwith(y).dropna().sort_values()
    ranked.rename("pearson_r").to_csv(output / "target_correlations.csv")
    selected = pd.concat([ranked.head(5), ranked.tail(5)]).index
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(numeric[selected].corr(), cmap="vlag", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation among features most associated with TARGET")
    save(fig, figures / "correlations.png")

    contingency = pd.crosstab(raw["NAME_EDUCATION_TYPE"], y)
    chi = stats.chi2_contingency(contingency)
    a, b = (clean.loc[y.eq(label), "AGE_YEARS"].dropna() for label in [0, 1])
    welch = stats.ttest_ind(a, b, equal_var=False)
    outliers = {}
    for name in ["AMT_INCOME_TOTAL", "AMT_CREDIT"]:
        q1, q3, p99 = raw[name].quantile([.25, .75, .99])
        iqr = q3 - q1
        outliers[name] = {"q1": q1, "q3": q3, "p99": p99, "max": raw[name].max(),
                          "outside_iqr_fences": int(((raw[name] < q1-1.5*iqr) | (raw[name] > q3+1.5*iqr)).sum())}
    return {
        "default_rate": float(y.mean()), "majority_accuracy": float(1-y.mean()),
        "employment_sentinel_count": int(raw["DAYS_EMPLOYED"].eq(365243).sum()),
        "rare_gender_xna_count": int(raw["CODE_GENDER"].eq("XNA").sum()),
        "zero_variance_columns": raw.columns[raw.nunique(dropna=True).le(1)].tolist(),
        "car_age_missing_by_car_ownership": null_by_car,
        "ext_source_3_missing_by_income_type": ext_by_income,
        "ext_source_missingness_chi_square": {"statistic": ext_test.statistic, "p_value": ext_test.pvalue},
        "outliers": outliers, "education_chi_squared": {"statistic": chi.statistic, "p_value": chi.pvalue,
        "cramers_v": float(np.sqrt(chi.statistic / contingency.to_numpy().sum()))},
        "age_welch_test": {"statistic": welch.statistic, "p_value": welch.pvalue, "mean_age_label_0": a.mean(), "mean_age_label_1": b.mean()},
        "education_default_rates": groups["mean"].to_dict(),
        "top_negative_correlations": ranked.head(5).to_dict(),
        "top_positive_correlations": ranked.tail(5).iloc[::-1].to_dict(),
    }


def tune_threshold(y, probabilities):
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    return float(thresholds[np.argmax(f1)])


def classification_metrics(y, probabilities, threshold):
    predicted = np.asarray(probabilities) >= threshold
    return {
        "threshold": threshold,
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    }


def evaluate(y, probabilities, threshold):
    return {
        "roc_auc": roc_auc_score(y, probabilities),
        "average_precision": average_precision_score(y, probabilities),
        "log_loss": log_loss(y, probabilities),
        "brier": brier_score_loss(y, probabilities),
        "default": classification_metrics(y, probabilities, 0.5),
        "tuned": classification_metrics(y, probabilities, threshold),
    }


def evaluation_figures(y, predictions, models, winner, figures):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray")
    for name, p in predictions.items():
        x, t, _ = roc_curve(y, p)
        ax.plot(x, t, label=f"{name} ({models[name]['test']['roc_auc']:.3f})")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Held-out ROC curves")
    ax.legend(fontsize=8)
    save(fig, figures / "roc.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axhline(np.mean(y), color="gray", linestyle="--")
    for name, p in predictions.items():
        precision, recall, _ = precision_recall_curve(y, p)
        ax.plot(recall, precision, label=f"{name} ({models[name]['test']['average_precision']:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Held-out precision–recall curves")
    ax.legend(fontsize=8)
    save(fig, figures / "precision_recall.png")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    for ax, key in zip(axes, ["default", "tuned"]):
        metric = models[winner]["test"][key]
        sns.heatmap(metric["confusion_matrix"], annot=True, fmt="d", cbar=False, cmap="Blues", ax=ax)
        ax.set(xlabel="Predicted", ylabel="Actual", title=f"Threshold {metric['threshold']:.3f}")
    save(fig, figures / "confusion_matrix.png")

