"""Part D: churn model, leakage check and outreach threshold.

Everything in Part D lives in this one file, and every random choice uses 42.
It trains on outputs/subscriber_features.csv (written by Part B): 2,388 subscribers, 331 churners.
The reference numbers in the brief hold only for exactly this seed, split, row order, model
settings and cost model, so the fixed set-up below follows the brief line by line.

This file grows over six tasks:
  * Fixed set-up: features, encoding, split, pipeline and cross-validation (used by every task)
  * Task 1: split and lazy baseline                -> outputs/split_and_baseline.json
            (Task 4 adds smote_train_rows and smote_train_churners to the same file)
  * Task 2: hunt for leakage                        -> outputs/leakage_scan.csv,
                                                       outputs/leakage_model_comparison.csv
  * Task 3: compare 16 model families               (added later)
  * Task 4: handle the class imbalance three ways   (added later)
  * Task 5: choose the outreach threshold by rupees (added later)
  * Task 6: read the model and score everyone       (added later)

Run from the repository root, after Part B:  python part_d_model.py
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES_PATH = os.path.join("outputs", "subscriber_features.csv")
SPLIT_BASELINE_PATH = os.path.join("outputs", "split_and_baseline.json")
LEAKAGE_SCAN_PATH = os.path.join("outputs", "leakage_scan.csv")
LEAKAGE_MODELS_PATH = os.path.join("outputs", "leakage_model_comparison.csv")

SEED = 42                     # every random choice in Part D
TEST_SIZE = 0.2
CV_FOLDS = 5
DECIMALS = 4

TARGET = "churned"
# The clean candidate features: nine numeric columns and two categorical ones.
NUMERIC_FEATURES = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
                    "tickets_90d", "avg_resolution_hours", "high_priority_tickets",
                    "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL_FEATURES = ["line", "contract"]
CANDIDATES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
# An empty count means "no ticket", so these two are filled with 0 before anything else.
COUNT_COLUMNS = ["tickets_90d", "high_priority_tickets"]
# Recorded as part of the cancellation process, i.e. AFTER the subscriber decided to leave.
LEAK_CANDIDATES = ["retention_offer_declined", "cancellation_reason"]
LEAK_FLAG_AUC = 0.90          # a single feature this predictive on its own is flagged as a leak


# ================================================================ fixed set-up

def load_features(path=FEATURES_PATH):
    """Read the feature table in its file order (by subscriber_id). Never sort or shuffle it:
    the train/test split depends on the row order. Empty counts become 0 straight away."""
    df = pd.read_csv(path, dtype={"subscriber_id": str})
    if not df["subscriber_id"].is_monotonic_increasing:
        raise ValueError(f"{path} must be in subscriber_id order")
    df[COUNT_COLUMNS] = df[COUNT_COLUMNS].fillna(0)
    return df


def encode(df):
    """One-hot encode line and contract BEFORE the split (drop_first=True): 12 numeric columns.
    After the count fill, avg_resolution_hours (no closed ticket) is the only missing feature;
    the pipeline's imputer fills it, using training rows only."""
    X = pd.get_dummies(df[CANDIDATES], columns=CATEGORICAL_FEATURES, drop_first=True).astype(float)
    y = df[TARGET].astype(int)
    return X, y


def split(X, y):
    """train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)."""
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)


def make_model_pipeline(model):
    """Median imputer -> standard scaler -> model, always fitted on training rows only."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def make_cv():
    """StratifiedKFold(5, shuffle=True, random_state=42), used on the training rows."""
    return StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)


def sample_std(values):
    """Standard deviation with n - 1 (NumPy's default is n, which is not what the brief asks)."""
    return float(np.std(values, ddof=1))


# ================================================================ Task 1: split and baseline

def split_and_baseline(X_train, X_test, y_train, y_test):
    """Sizes of the split and the score of the 'lazy model', which predicts 'does not churn'
    for everyone, on the test rows. Its accuracy looks high only because churners are rare;
    its recall is 0 because it never finds a single churner."""
    lazy_predictions = np.zeros(len(y_test), dtype=int)
    return {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_predictions)), DECIMALS),
        "lazy_recall": round(float(recall_score(y_test, lazy_predictions, zero_division=0)), DECIMALS),
    }


# ================================================================ Task 2: hunt for leakage

def logistic_regression():
    """The plain logistic regression used throughout Part D."""
    return LogisticRegression(max_iter=1000, random_state=SEED)


def cancellation_flag(df):
    """cancellation_reason as a 0/1 indicator: 1 when the text is not empty."""
    return df["cancellation_reason"].fillna("").astype(str).str.strip().ne("").astype(int)


def leakage_scan(df, y):
    """Direction-free single-feature ROC-AUC, max(a, 1 - a), of each of the nine numeric
    candidates and the two leak candidates, on all 2,388 rows. AUC 0.5 = no signal,
    1.0 = the feature alone separates churners perfectly. Flagged when >= 0.90.
    The dummy-encoded line and contract columns are not scanned."""
    scan = df[NUMERIC_FEATURES].copy()
    scan["avg_resolution_hours"] = scan["avg_resolution_hours"].fillna(
        scan["avg_resolution_hours"].median())
    scan["retention_offer_declined"] = df["retention_offer_declined"]
    scan["cancellation_reason"] = cancellation_flag(df)

    rows = []
    for feature in scan.columns:
        auc = roc_auc_score(y, scan[feature])
        auc = max(auc, 1 - auc)        # a feature that predicts "stays" is as useful as one for "leaves"
        rows.append({"feature": feature, "single_feature_auc": round(float(auc), DECIMALS),
                     "flagged": bool(auc >= LEAK_FLAG_AUC)})
    return pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])


def coefficient_summary(pipeline):
    """Largest absolute coefficient, and the median absolute coefficient of all the others."""
    coefs = np.abs(pipeline[-1].coef_[0])
    largest = int(np.argmax(coefs))
    return float(coefs[largest]), float(np.median(np.delete(coefs, largest)))


def leakage_model_comparison(df, X, y, X_train, X_test, y_train, y_test):
    """Train the logistic regression twice on the SAME training rows: on the clean features, and
    on the clean features plus the two leak candidates. Score both on the test rows."""
    X_leaky = X.copy()
    X_leaky["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
    X_leaky["cancellation_reason"] = cancellation_flag(df).astype(float)

    variants = {
        "clean": (X_train, X_test),
        "with_leaks": (X_leaky.loc[X_train.index], X_leaky.loc[X_test.index]),
    }
    rows = []
    for name, (train_rows, test_rows) in variants.items():
        model = make_model_pipeline(logistic_regression()).fit(train_rows, y_train)
        test_auc = roc_auc_score(y_test, model.predict_proba(test_rows)[:, 1])
        largest, median_others = coefficient_summary(model)
        rows.append({"variant": name, "test_auc": round(float(test_auc), DECIMALS),
                     "largest_abs_coefficient": round(largest, DECIMALS),
                     "median_abs_other_coefficients": round(median_others, DECIMALS)})
    return pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient",
                                       "median_abs_other_coefficients"])


def write_csv(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def write_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ================================================================ run

def main():
    # Fixed set-up
    df = load_features()
    X, y = encode(df)
    X_train, X_test, y_train, y_test = split(X, y)
    print(f"Features: {X.shape[0]} rows x {X.shape[1]} columns -> {list(X.columns)}")
    print(f"Churners: {int(y.sum())} of {len(y)} ({y.mean():.1%})")

    # Task 1: split and lazy baseline
    baseline = split_and_baseline(X_train, X_test, y_train, y_test)
    # Task 4 will add smote_train_rows and smote_train_churners here before writing.
    write_json(baseline, SPLIT_BASELINE_PATH)
    print(f"Wrote {SPLIT_BASELINE_PATH}")
    for key, value in baseline.items():
        print(f"  {key}: {value}")

    # Task 2: hunt for leakage (every later task uses the clean feature set only)
    scan = leakage_scan(df, y)
    write_csv(scan, LEAKAGE_SCAN_PATH)
    print(f"Wrote {LEAKAGE_SCAN_PATH}")
    print(scan.to_string(index=False))
    comparison = leakage_model_comparison(df, X, y, X_train, X_test, y_train, y_test)
    write_csv(comparison, LEAKAGE_MODELS_PATH)
    print(f"Wrote {LEAKAGE_MODELS_PATH}")
    print(comparison.to_string(index=False))

    # Tasks 3-6 will be called from here.


if __name__ == "__main__":
    main()