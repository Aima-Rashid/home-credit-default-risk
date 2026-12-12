"""Data loading, deterministic cleaning, and fold-fitted preprocessing."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

ROOT = Path(__file__).resolve().parents[1]
CLEANED = ROOT / "cleaned_data"
SEED = 42
ID = "SK_ID_CURR"
TARGET = "TARGET"
HIGH_CARDINALITY = ["ORGANIZATION_TYPE", "OCCUPATION_TYPE"]
LOG_COLUMNS = ["AMT_INCOME_TOTAL", "AMT_CREDIT"]
MISSING = "__MISSING__"
FEATURES = {
    "CREDIT_TO_INCOME": ("AMT_CREDIT", "AMT_INCOME_TOTAL"),
    "ANNUITY_TO_INCOME": ("AMT_ANNUITY", "AMT_INCOME_TOTAL"),
    "ANNUITY_TO_CREDIT": ("AMT_ANNUITY", "AMT_CREDIT"),
    "CREDIT_TO_GOODS": ("AMT_CREDIT", "AMT_GOODS_PRICE"),
    "EMPLOYED_TO_AGE": ("EMPLOYED_YEARS", "AGE_YEARS"),
    "INCOME_PER_FAMILY_MEMBER": ("AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"),
}


def load_data(data_dir):
    train = pd.read_csv(data_dir / "application_train.csv")
    test = pd.read_csv(data_dir / "application_test.csv")
    dictionary = pd.read_csv(data_dir / "HomeCredit_columns_description.csv", encoding="cp1252")
    if train.shape != (307511, 122) or test.shape != (48744, 121):
        raise ValueError(f"Unexpected application file dimensions: {train.shape}, {test.shape}")
    if TARGET in test or set(train.drop(columns=TARGET)) != set(test):
        raise ValueError("Training and inference schemas do not match.")
    if set(train[TARGET].unique()) != {0, 1}:
        raise ValueError("Expected binary, complete training labels.")
    for frame in (train, test):
        if frame[ID].isna().any() or not frame[ID].is_unique:
            raise ValueError("Application IDs must be present and unique.")
    if set(train[ID]).intersection(test[ID]):
        raise ValueError("Training and inference application IDs overlap.")
    return train, test, dictionary


def clean_features(raw):
    """Apply only row-level rules. No distribution statistics are learned here."""
    frame = raw.drop(columns=[ID, TARGET], errors="ignore").copy()
    frame["DAYS_EMPLOYED_ANOM"] = frame["DAYS_EMPLOYED"].eq(365243).astype("int8")
    frame["EMPLOYED_YEARS"] = -frame.pop("DAYS_EMPLOYED").where(frame["DAYS_EMPLOYED_ANOM"].eq(0)) / 365.25
    frame["AGE_YEARS"] = -frame.pop("DAYS_BIRTH") / 365.25
    frame["ID_PUBLISH_DAYS_AGO"] = -frame.pop("DAYS_ID_PUBLISH")
    frame["CODE_GENDER"] = frame["CODE_GENDER"].replace("XNA", np.nan)
    for feature, (numerator, denominator) in FEATURES.items():
        frame[feature] = frame[numerator].div(frame[denominator].where(frame[denominator].gt(0)))
    for name in LOG_COLUMNS:
        frame[name + "_LOG1P"] = np.log1p(frame.pop(name))
    return frame


class DropMostlyMissing(TransformerMixin, BaseEstimator):
    """Learn which columns to keep from the current training fold."""

    def __init__(self, threshold=0.70):
        self.threshold = threshold

    def fit(self, X, y=None):
        self.columns_ = X.columns[X.isna().mean().le(self.threshold)].tolist()
        return self

    def transform(self, X):
        return X.loc[:, self.columns_]


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    """Map categories to proportions from the fitted subset, with 0 for unseen values."""

    def fit(self, X, y=None):
        self.feature_names_in_ = X.columns.to_numpy()
        self.frequencies_ = {
            column: X[column].fillna(MISSING).value_counts(normalize=True)
            for column in self.feature_names_in_
        }
        return self

    def transform(self, X):
        return np.column_stack([
            X[column].fillna(MISSING).map(mapping).fillna(0).to_numpy()
            for column, mapping in self.frequencies_.items()
        ])

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{name}_frequency" for name in self.feature_names_in_])


def select_high(frame):
    return [name for name in HIGH_CARDINALITY if name in frame.columns]


def select_low(frame):
    return [name for name in frame.select_dtypes(exclude="number") if name not in HIGH_CARDINALITY]


def clip_scaled(matrix):
    # Keep isolated extremes from dominating optimization after robust scaling.
    return np.clip(matrix, -12, 12)


def make_preprocessor():
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", RobustScaler()),
        ("clip", FunctionTransformer(clip_scaled, feature_names_out="one-to-one")),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=MISSING)),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)),
    ])
    columns = ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include=np.number)),
        ("category", categorical, select_low),
        ("frequency", FrequencyEncoder(), select_high),
    ], sparse_threshold=1.0)
    return Pipeline([("drop_missing", DropMostlyMissing()), ("columns", columns)])

