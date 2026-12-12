"""Reproduce the full Home Credit experiment and its artifacts."""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from src.evaluation import audit, evaluate, evaluation_figures, save, tune_threshold
from src.preprocessing import CLEANED, ID, ROOT, SEED, TARGET, clean_features, load_data, make_preprocessor


def model_grid(threads):
    def logistic(c, l1_ratio, weight=None):
        return LogisticRegression(C=c, l1_ratio=l1_ratio, solver="liblinear", class_weight=weight,
                                  max_iter=300, tol=1e-4, random_state=SEED)

    return {
        "Weak-penalty logistic": {"C=1000": logistic(1000, 0)},
        "Ridge logistic": {f"C={c}, balanced": logistic(c, 0, "balanced") for c in (0.03, 1.0)},
        "Lasso logistic": {f"C={c}, balanced": logistic(c, 1, "balanced") for c in (0.003, 0.03)},
        "Decision tree": {
            f"depth={d}, balanced": DecisionTreeClassifier(max_depth=d, min_samples_leaf=100,
                                                            class_weight="balanced", random_state=SEED)
            for d in (4, 7)
        },
        "Random forest": {
            "48 trees, depth=9, balanced_subsample": RandomForestClassifier(
                n_estimators=48, max_depth=9, max_samples=0.45, min_samples_leaf=30,
                class_weight="balanced_subsample", n_jobs=threads, random_state=SEED)
        },
        "Histogram gradient boosting": {
            f"leaves={n}, early stopping": HistGradientBoostingClassifier(
                max_leaf_nodes=n, max_bins=63, max_iter=95, early_stopping=True, random_state=SEED)
            for n in (15, 31)
        },
    }


def matrix_for(name, matrix):
    if name == "Histogram gradient boosting":
        return matrix.astype(np.float32).toarray()
    return matrix


def fitting_indices(index, labels, budget):
    if budget and len(index) > budget:
        selected, _ = train_test_split(index, train_size=budget, stratify=labels.loc[index], random_state=SEED)
        return selected
    return index


def compare_cv(X, y, grid, budget):
    """Fit preprocessing once per fold and reuse the matrices across candidates."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = {name: {key: [] for key in candidates} for name, candidates in grid.items()}
    for fold, (train, valid) in enumerate(cv.split(X, y), start=1):
        pre = make_preprocessor()
        fit_ids = fitting_indices(X.index[train], y, budget)
        x_train = pre.fit_transform(X.loc[fit_ids])
        x_valid = pre.transform(X.iloc[valid])
        for name, candidates in grid.items():
            a, b = matrix_for(name, x_train), matrix_for(name, x_valid)
            for key, estimator in candidates.items():
                fitted = clone(estimator).fit(a, y.loc[fit_ids])
                auc = roc_auc_score(y.iloc[valid], fitted.predict_proba(b)[:, 1])
                scores[name][key].append(auc)
                print(f"CV fold {fold}: {name} / {key} => {auc:.4f}", flush=True)
        del a, b
    return scores


def ols_diagnostic(x_train, y_train, x_valid, y_valid, figures):
    import matplotlib.pyplot as plt

    model = LinearRegression(tol=1e-6).fit(x_train, y_train)
    scores = model.predict(x_valid)
    residuals = y_valid.to_numpy() - scores
    spread = pd.DataFrame({"score": scores, "residual": residuals})
    spread["band"] = pd.qcut(scores, 5, duplicates="drop")
    bands = spread.groupby("band", observed=True)["residual"].std().tolist()

    # Perturb one design-matrix entry beyond its normal scaled range to demonstrate leverage.
    contaminated = x_train.tolil(copy=True)
    contaminated[0, 0] = 10000.0
    shifted = LinearRegression(tol=1e-6).fit(contaminated.tocsr(), y_train).predict(x_valid)
    change = np.abs(shifted - scores)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].scatter(scores[::10], residuals[::10], alpha=.15, s=6)
    axes[0].axhline(0, color="gray")
    axes[0].set(xlabel="OLS score", ylabel="Residual", title="Validation residuals")
    axes[1].bar(range(1, len(bands)+1), bands)
    axes[1].set(xlabel="OLS score quintile", ylabel="Residual standard deviation", title="Spread varies across score bands")
    save(fig, figures / "ols.png")
    return {"min": scores.min(), "max": scores.max(), "below_zero": int(np.sum(scores < 0)),
            "above_one": int(np.sum(scores > 1)), "residual_sd_by_quintile": bands,
            "outlier_experiment_mean_absolute_score_shift": change.mean(),
            "outlier_experiment_max_absolute_score_shift": change.max(),
            "validation_roc_auc": roc_auc_score(y_valid, scores)}


def model_interpretation(fitted, model_results, pre, validation, y_valid, figures, output):
    import matplotlib.pyplot as plt
    from sklearn.inspection import permutation_importance

    names = pre.named_steps["columns"].get_feature_names_out()
    logistic_names = [name for name in fitted if name.endswith("logistic")]
    best_logistic = max(logistic_names, key=lambda name: model_results[name]["cv_mean"])
    coefficients = fitted[best_logistic].coef_.ravel()
    coef = pd.DataFrame({"feature": names, "coefficient": coefficients,
                         "odds_ratio": np.exp(coefficients)})
    coef["abs_coefficient"] = coef["coefficient"].abs()
    coef.sort_values("abs_coefficient", ascending=False).to_csv(output / "logistic_odds_ratios.csv", index=False)
    lasso = fitted["Lasso logistic"].coef_.ravel()
    pd.DataFrame({"feature": names, "coefficient": lasso}).to_csv(output / "lasso_coefficients.csv", index=False)
    zeroed = names[np.isclose(lasso, 0)].tolist()
    ridge = fitted["Ridge logistic"].coef_.ravel()
    weak = fitted["Weak-penalty logistic"].coef_.ravel()
    winner = max(model_results, key=lambda name: model_results[name]["cv_mean"])
    # Validation sampling keeps permutation runs practical; the holdout is reserved for evaluation.
    subset = validation.sample(n=min(2000, len(validation)), random_state=SEED)
    inference = Pipeline([("preprocessing", pre)])
    # Reuse the full raw-feature path so that one-hot groups move together.
    from sklearn.base import BaseEstimator, ClassifierMixin
    class FittedPredictionAdapter(ClassifierMixin, BaseEstimator):
        def fit(self, X, y=None):
            return self

        def predict_proba(self, X):
            return fitted[winner].predict_proba(matrix_for(winner, inference.transform(X)))

    adapter = FittedPredictionAdapter()
    adapter.classes_ = np.asarray([0, 1])
    importance = permutation_importance(adapter, subset, y_valid.loc[subset.index],
                                        scoring="roc_auc", n_repeats=2, random_state=SEED)
    importance_df = pd.DataFrame({"feature": subset.columns, "mean_auc_drop": importance.importances_mean,
                                  "std_auc_drop": importance.importances_std}).sort_values("mean_auc_drop", ascending=False)
    importance_df.to_csv(output / "permutation_importance.csv", index=False)
    top = importance_df.head(12).sort_values("mean_auc_drop")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["feature"], top["mean_auc_drop"], color="#286b8b")
    ax.set(xlabel="Mean validation ROC-AUC decrease after shuffling", title=f"Feature importance · {winner}")
    save(fig, figures / "importance.png")
    return {"best_logistic": best_logistic, "lasso_zero_count": len(zeroed), "lasso_zero_features": zeroed,
            "coefficient_count": len(names), "ridge_l2_norm": np.linalg.norm(ridge),
            "weak_penalty_l2_norm": np.linalg.norm(weak),
            "leading_odds_ratios": coef.sort_values("abs_coefficient", ascending=False).head(8).to_dict("records"),
            "leading_importances": importance_df.head(8).to_dict("records")}


def split_data(labels):
    """Stratified 60/20/20 split, made before any imputer, encoder, scaler or model is fitted."""
    dev_idx, test_idx = train_test_split(labels.index, test_size=.20, stratify=labels, random_state=SEED)
    train_idx, valid_idx = train_test_split(dev_idx, test_size=.25, stratify=labels.loc[dev_idx], random_state=SEED)
    return train_idx, valid_idx, test_idx


def split_column(index, train_idx, valid_idx, test_idx):
    split = pd.Series("train", index=index)
    split.loc[valid_idx] = "validation"
    split.loc[test_idx] = "holdout"
    return split


def save_cleaned(clean, raw, labels, split, inference, unlabeled, folder):
    """Write the cleaned datasets: row-level cleaning + engineered features, with the split assignment."""
    folder.mkdir(parents=True, exist_ok=True)
    gz = {"method": "gzip", "compresslevel": 6, "mtime": 1}
    clean.assign(**{ID: raw[ID], TARGET: labels, "SPLIT": split}).to_csv(folder / "cleaned_train.csv.gz", index=False, compression=gz)
    inference.assign(**{ID: unlabeled[ID]}).to_csv(folder / "cleaned_test.csv.gz", index=False, compression=gz)


def load_cleaned(folder=CLEANED):
    """Read the cleaned datasets back and return feature frames, labels and split indices."""
    train = pd.read_csv(folder / "cleaned_train.csv.gz")
    test = pd.read_csv(folder / "cleaned_test.csv.gz")
    parts = {name: train.index[train["SPLIT"].eq(name)] for name in ("train", "validation", "holdout")}
    return train, test, parts


def fit_final_models(X, y, V, v, H, h, grid, scores, fit_rows, figures):
    """Refit each family's best CV configuration on the training split, tune thresholds on validation, score the holdout."""
    fit_ids = fitting_indices(X.index, y, fit_rows)
    fit_y = y.loc[fit_ids]
    pre = make_preprocessor()
    a, b, c = pre.fit_transform(X.loc[fit_ids]), pre.transform(V), pre.transform(H)
    ols = ols_diagnostic(a, fit_y, b, v, figures)
    pred, results, fitted = {}, {}, {}
    for name, candidates in grid.items():
        key = max(candidates, key=lambda candidate: np.mean(scores[name][candidate]))
        model = clone(candidates[key]).fit(matrix_for(name, a), fit_y)
        valid_prob = model.predict_proba(matrix_for(name, b))[:, 1]
        threshold = tune_threshold(v, valid_prob)
        pred[name] = model.predict_proba(matrix_for(name, c))[:, 1]
        results[name] = {"configuration": key, "cv_mean": np.mean(scores[name][key]),
                         "cv_std": np.std(scores[name][key], ddof=1), "candidate_cv_scores": scores[name],
                         "validation_roc_auc": roc_auc_score(v, valid_prob),
                         "validation_threshold": threshold, "test": evaluate(h, pred[name], threshold)}
        fitted[name] = model
        print(f"Holdout: {name} => {results[name]['test']['roc_auc']:.4f}", flush=True)
    return {"preprocessor": pre, "fitted": fitted, "results": results, "holdout_probabilities": pred,
            "ols": ols, "final_fit_rows": len(fit_ids), "fitting_budget": fit_rows}


def leaderboard_table(results):
    table = []
    for name, result in sorted(results.items(), key=lambda item: -item[1]["cv_mean"]):
        row = {"model": name, "configuration": result["configuration"], "cv_roc_auc": result["cv_mean"],
               "cv_std": result["cv_std"], "test_roc_auc": result["test"]["roc_auc"],
               "average_precision": result["test"]["average_precision"], "log_loss": result["test"]["log_loss"],
               "brier": result["test"]["brier"]}
        for phase in ("default", "tuned"):
            row.update({f"{phase}_{key}": result["test"][phase][key] for key in ("threshold", "precision", "recall", "f1")})
        table.append(row)
    return pd.DataFrame(table)


def evaluate_and_save(models, V, v, h, holdout_ids, inference, inference_ids, output, extra):
    """Phase 5: figures, interpretation, predictions, leaderboard and metrics.json."""
    figures = output / "figures"
    pre, fitted, results, pred = (models[k] for k in ("preprocessor", "fitted", "results", "holdout_probabilities"))
    winner = max(results, key=lambda name: results[name]["cv_mean"])
    evaluation_figures(h, pred, results, winner, figures)
    interpretation = model_interpretation(fitted, results, pre, V, v, figures, output)
    probability = fitted[winner].predict_proba(matrix_for(winner, pre.transform(inference)))[:, 1]
    predictions = pd.DataFrame({ID: inference_ids, TARGET: probability})
    predictions.to_csv(output / "predictions.csv", index=False)
    flagged = pred[winner] >= results[winner]["validation_threshold"]
    error = pd.DataFrame({ID: holdout_ids, TARGET: h.to_numpy(), "probability": pred[winner], "prediction": flagged.astype(int)})
    error["error_type"] = np.select([h.eq(0).to_numpy() & flagged, h.eq(1).to_numpy() & ~flagged], ["FP", "FN"], default="correct")
    error.to_csv(output / "holdout_predictions.csv", index=False)
    joblib.dump({"preprocessor": pre, "estimator": fitted[winner], "model_name": winner,
                 "threshold": results[winner]["validation_threshold"]}, output / "model.joblib")
    leaderboard = leaderboard_table(results)
    leaderboard.to_csv(output / "leaderboard.csv", index=False)
    metrics = {"seed": SEED, "fitting_budget": models["fitting_budget"], "final_fit_rows": models["final_fit_rows"],
               **extra, "ols": models["ols"], "models": results, "selected_model": winner,
               "interpretation": interpretation,
               "dropped_columns": sorted(set(V.columns) - set(pre.named_steps["drop_missing"].columns_))}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, default=lambda x: x.item(), allow_nan=False), encoding="utf-8")
    print(f"Finished. Selected by cross-validation: {winner}", flush=True)
    return metrics, leaderboard, predictions, error


def run(data_dir, output, threads, fit_rows=50000):
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    raw, unlabeled, dictionary = load_data(data_dir)
    labels = raw[TARGET]
    train_idx, valid_idx, test_idx = split_data(labels)
    clean = clean_features(raw)
    inference = clean_features(unlabeled)
    save_cleaned(clean, raw, labels, split_column(raw.index, train_idx, valid_idx, test_idx), inference, unlabeled, CLEANED)
    X, V, H = (clean.loc[ids] for ids in (train_idx, valid_idx, test_idx))
    y, v, h = (labels.loc[ids] for ids in (train_idx, valid_idx, test_idx))
    eda = audit(raw.loc[train_idx], X, y, dictionary, output, figures)
    print(f"Rows: training={len(X)}, validation={len(V)}, holdout={len(H)}", flush=True)
    grid = model_grid(threads)
    scores = compare_cv(X, y, grid, fit_rows)
    models = fit_final_models(X, y, V, v, H, h, grid, scores, fit_rows, figures)
    extra = {"train_shape": raw.shape, "inference_shape": unlabeled.shape, "dictionary_shape": dictionary.shape,
             "split_rows": {"training": len(X), "validation": len(V), "holdout": len(H)}, "eda": eda}
    evaluate_and_save(models, V, v, h, raw.loc[test_idx, ID].to_numpy(), inference, unlabeled[ID], output, extra)


def main():
    import matplotlib
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=type(ROOT), default=ROOT / "data")
    parser.add_argument("--output", type=type(ROOT), default=ROOT / "outputs")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--fit-rows", type=int, default=50000, help="Stratified fitting budget per fold; 0 uses all rows")
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args.data_dir, args.output, args.threads, args.fit_rows)


if __name__ == "__main__":
    main()

