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
  * Task 3: compare 16 model families               -> outputs/model_comparison.csv
  * Task 4: handle the class imbalance three ways   -> outputs/imbalance_comparison.csv,
                                                       smote_train_rows / smote_train_churners
                                                       in outputs/split_and_baseline.json
  * Task 5: choose the outreach threshold by rupees -> outputs/threshold_table.csv,
                                                       outputs/chosen_threshold.json
            plus, for README D-4: outputs/threshold_cost_doubled.csv, outputs/threshold_tradeoff.json
  * Task 6: read the model and score everyone       -> outputs/lr_coefficients.csv,
                                                       outputs/churn_scores.csv,
                                                       outputs/churn_scores_summary.json

Run from the repository root, after Part B:  python part_d_model.py
"""
import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES_PATH = os.path.join("outputs", "subscriber_features.csv")
SPLIT_BASELINE_PATH = os.path.join("outputs", "split_and_baseline.json")
LEAKAGE_SCAN_PATH = os.path.join("outputs", "leakage_scan.csv")
LEAKAGE_MODELS_PATH = os.path.join("outputs", "leakage_model_comparison.csv")
MODEL_COMPARISON_PATH = os.path.join("outputs", "model_comparison.csv")
IMBALANCE_PATH = os.path.join("outputs", "imbalance_comparison.csv")
THRESHOLD_TABLE_PATH = os.path.join("outputs", "threshold_table.csv")
CHOSEN_THRESHOLD_PATH = os.path.join("outputs", "chosen_threshold.json")
THRESHOLD_DOUBLED_PATH = os.path.join("outputs", "threshold_cost_doubled.csv")
THRESHOLD_TRADEOFF_PATH = os.path.join("outputs", "threshold_tradeoff.json")
COEFFICIENTS_PATH = os.path.join("outputs", "lr_coefficients.csv")
CHURN_SCORES_PATH = os.path.join("outputs", "churn_scores.csv")
CHURN_SUMMARY_PATH = os.path.join("outputs", "churn_scores_summary.json")

SEED = 42                     # every random choice in Part D
TEST_SIZE = 0.2
CV_FOLDS = 5
DECIMALS = 4

# Task 5 economics (fixed by the brief), in INR
CONTACT_COST_INR = 500        # cost of contacting one subscriber
RETAINED_SHARE = 0.35         # share of contacted churners who are retained
RETAINED_VALUE_INR = 4800     # value of one retained subscriber
# 0.10, 0.15, ..., 0.70 (13 values); round() removes floating-point noise such as 0.15000000000000002
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]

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


# ================================================================ Task 3: compare model families

def candidate_models():
    """The sixteen models of the brief, by name. random_state=42 wherever the class accepts it
    (KNN has no randomness); max_iter=1000 for logistic regression; KNN is Euclidean unless p=1."""
    return {
        "lr": logistic_regression(),
        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "knn_k7": KNeighborsClassifier(n_neighbors=7),
        "knn_k9": KNeighborsClassifier(n_neighbors=9),
        "knn_k11": KNeighborsClassifier(n_neighbors=11),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=SEED),
        "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=SEED),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=SEED),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=SEED),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "gb_lr0.1": GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100,
                                               random_state=SEED),
        "gb_lr0.5": GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100,
                                               random_state=SEED),
    }


MODEL_COMPARISON_COLUMNS = ["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std",
                            "cv_auc_low", "cv_auc_high", "cv_accuracy_mean",
                            "train_accuracy_mean", "fit_seconds_mean"]


def compare_models(X_train, y_train):
    """5-fold stratified cross-validation of every model inside the imputer -> scaler pipeline,
    on the training rows only. Means and sample standard deviations (n - 1) over the folds;
    cv_auc_low / cv_auc_high = mean -/+ 2 x std. train_accuracy_mean is the accuracy on the
    folds each model was trained on: far above cv accuracy means the model memorises."""
    rows = []
    for name, model in candidate_models().items():
        scores = cross_validate(make_model_pipeline(model), X_train, y_train, cv=make_cv(),
                                scoring=["f1", "roc_auc", "accuracy"], return_train_score=True)
        f1, auc = scores["test_f1"], scores["test_roc_auc"]
        auc_mean, auc_std = float(np.mean(auc)), sample_std(auc)
        rows.append({
            "model": name,
            "cv_f1_mean": round(float(np.mean(f1)), DECIMALS),
            "cv_f1_std": round(sample_std(f1), DECIMALS),
            "cv_auc_mean": round(auc_mean, DECIMALS),
            "cv_auc_std": round(auc_std, DECIMALS),
            "cv_auc_low": round(auc_mean - 2 * auc_std, DECIMALS),
            "cv_auc_high": round(auc_mean + 2 * auc_std, DECIMALS),
            "cv_accuracy_mean": round(float(np.mean(scores["test_accuracy"])), DECIMALS),
            "train_accuracy_mean": round(float(np.mean(scores["train_accuracy"])), DECIMALS),
            "fit_seconds_mean": round(float(np.mean(scores["fit_time"])), DECIMALS),
        })
    return pd.DataFrame(rows, columns=MODEL_COMPARISON_COLUMNS)


# ================================================================ Task 4: handle the imbalance

def fit_preprocessing(X_train, X_test):
    """Fit the median imputer and the scaler on the TRAINING rows only, then transform both sets.
    The test rows are transformed with what was learned from the training rows, never refitted."""
    imputer = SimpleImputer(strategy="median").fit(X_train)
    scaler = StandardScaler().fit(imputer.transform(X_train))
    return scaler.transform(imputer.transform(X_train)), scaler.transform(imputer.transform(X_test))


def score_at_default_cutoff(model, X_test_scaled, y_test):
    """Accuracy, precision, recall and F1 at the default 0.5 cut-off (model.predict), plus
    ROC-AUC from the predicted probabilities."""
    predicted = model.predict(X_test_scaled)
    probability = model.predict_proba(X_test_scaled)[:, 1]
    return {
        "accuracy": round(float(accuracy_score(y_test, predicted)), DECIMALS),
        "precision": round(float(precision_score(y_test, predicted, zero_division=0)), DECIMALS),
        "recall": round(float(recall_score(y_test, predicted, zero_division=0)), DECIMALS),
        "f1": round(float(f1_score(y_test, predicted, zero_division=0)), DECIMALS),
        "roc_auc": round(float(roc_auc_score(y_test, probability)), DECIMALS),
    }


def imbalance_comparison(X_train, X_test, y_train, y_test):
    """Logistic regression three ways, all scored on the same 478 test rows:
      none                   no correction for the 13.9% churn rate
      class_weight_balanced  mistakes on the rare class (churners) cost more during training
      smote                  synthetic churners are added to the SCALED TRAINING rows only
                             (SMOTE(random_state=42).fit_resample); the test rows are never resampled
    Returns (results DataFrame, smote_counts dict)."""
    X_train_scaled, X_test_scaled = fit_preprocessing(X_train, X_test)

    none = logistic_regression().fit(X_train_scaled, y_train)
    balanced = LogisticRegression(max_iter=1000, random_state=SEED,
                                  class_weight="balanced").fit(X_train_scaled, y_train)
    X_smote, y_smote = SMOTE(random_state=SEED).fit_resample(X_train_scaled, y_train)
    smote = logistic_regression().fit(X_smote, y_smote)

    rows = []
    for name, model in [("none", none), ("class_weight_balanced", balanced), ("smote", smote)]:
        rows.append({"strategy": name, **score_at_default_cutoff(model, X_test_scaled, y_test)})
    results = pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"])
    smote_counts = {"smote_train_rows": int(len(y_smote)),
                    "smote_train_churners": int(np.sum(y_smote))}
    return results, smote_counts


# ================================================================ Task 5: threshold by money

def net_value_inr(tp, fp, contact_cost=CONTACT_COST_INR):
    """net_value_inr = tp x 0.35 x 4800 - (tp + fp) x contact cost: the value of the churners
    the calls retain, minus the cost of every call made."""
    return tp * RETAINED_SHARE * RETAINED_VALUE_INR - (tp + fp) * contact_cost


def threshold_table(probability, y_true, contact_cost=CONTACT_COST_INR):
    """One row per threshold. A subscriber is contacted when the churn probability is AT LEAST
    the threshold. tp = churners contacted, fp = stayers contacted, fn = churners missed."""
    y_true = np.asarray(y_true)
    rows = []
    for threshold in THRESHOLDS:
        contacted = probability >= threshold
        tp = int(np.sum(contacted & (y_true == 1)))
        fp = int(np.sum(contacted & (y_true == 0)))
        fn = int(np.sum(~contacted & (y_true == 1)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
                     "precision": round(precision, DECIMALS), "recall": round(recall, DECIMALS),
                     "f1": round(f1, DECIMALS),
                     "net_value_inr": round(net_value_inr(tp, fp, contact_cost), 2)})
    return pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall",
                                       "f1", "net_value_inr"])


def best_row(table, column):
    """The row with the highest value in `column`; on a tie, the LOWER threshold.
    Values within 1e-9 of the best count as a tie (floating-point noise)."""
    best = table[column].max()
    tied = table[np.isclose(table[column], best, rtol=0, atol=1e-9)]
    return tied.sort_values("threshold").iloc[0]


def plain_lr_test_probabilities(X_train, X_test, y_train):
    """The plain logistic regression from the training split, as in Task 2's clean variant."""
    model = make_model_pipeline(logistic_regression()).fit(X_train, y_train)
    return model, model.predict_proba(X_test)[:, 1]


def choose_threshold(probability, y_test):
    """The threshold table at INR 500 per contact, the chosen thresholds, and the same table
    with the contact cost doubled to INR 1,000 (for README D-4)."""
    table = threshold_table(probability, y_test)
    by_money = best_row(table, "net_value_inr")
    by_f1 = best_row(table, "f1")
    chosen = {
        "threshold": float(by_money["threshold"]),
        "net_value_inr": float(by_money["net_value_inr"]),
        "f1_optimal_threshold": float(by_f1["threshold"]),
        "net_value_at_f1_optimal_inr": float(by_f1["net_value_inr"]),
    }

    doubled_cost = 2 * CONTACT_COST_INR
    doubled = threshold_table(probability, y_test, contact_cost=doubled_cost)
    doubled_best = best_row(doubled, "net_value_inr")
    tradeoff = {
        "test_subscribers": int(len(y_test)),
        "net_value_threshold": chosen["threshold"],
        "f1_optimal_threshold": chosen["f1_optimal_threshold"],
        "rupees_lost_by_choosing_f1_threshold_inr": round(
            chosen["net_value_inr"] - chosen["net_value_at_f1_optimal_inr"], 2),
        "f1_at_net_value_threshold": float(by_money["f1"]),
        "f1_at_f1_optimal_threshold": float(by_f1["f1"]),
        "doubled_contact_cost_inr": doubled_cost,
        "best_threshold_at_doubled_cost": float(doubled_best["threshold"]),
        "net_value_at_doubled_cost_inr": float(doubled_best["net_value_inr"]),
        "net_value_at_doubled_cost_if_threshold_kept_inr": float(
            doubled.loc[doubled["threshold"] == chosen["threshold"], "net_value_inr"].iloc[0]),
        "best_at_top_of_tested_grid": bool(doubled_best["threshold"] == max(THRESHOLDS)),
    }
    return table, chosen, doubled, tradeoff


# ================================================================ Task 6: read the model, score everyone

RISK_BANDS = ["High", "Medium", "Low"]


def lr_coefficients(lr_pipeline, feature_names):
    """The 12 coefficients of the plain logistic regression fitted on the training rows. The
    features were standardised, so each coefficient is the change in log-odds of churn for a
    one-standard-deviation increase: the sign gives the direction, the size compares features."""
    return pd.DataFrame({"feature": list(feature_names),
                         "coefficient": np.round(lr_pipeline[-1].coef_[0], DECIMALS)},
                        columns=["feature", "coefficient"])


def out_of_fold_probabilities(X, y):
    """Churn probability for all 2,388 subscribers, each predicted by a model trained on the
    OTHER four folds: cross_val_predict(pipeline, X, y, cv=StratifiedKFold(5, shuffle=True,
    random_state=42), method="predict_proba"). No subscriber is scored by a model that saw them."""
    probability = cross_val_predict(make_model_pipeline(logistic_regression()), X, y,
                                    cv=make_cv(), method="predict_proba")[:,1]
    return np.round(probability, DECIMALS)


def risk_band(probability, threshold):
    """High when the probability is at least T, Medium when at least T / 2, otherwise Low."""
    return np.where(probability >= threshold, "High",
                    np.where(probability >= threshold / 2, "Medium", "Low"))


def score_everyone(df, X, y, threshold):
    """churn_scores (subscriber_id, churn_probability, risk_band) in file order, and its summary:
    out-of-fold ROC-AUC, the threshold, the rows per band and the ACTUAL churn rate per band."""
    probability = out_of_fold_probabilities(X, y)
    bands = risk_band(probability, threshold)
    scores = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": probability,
                           "risk_band": bands}, columns=["subscriber_id", "churn_probability", "risk_band"])
    actual = y.to_numpy()
    summary = {
        "oof_roc_auc": round(float(roc_auc_score(actual, probability)), DECIMALS),
        "threshold": float(threshold),
        "rows_per_band": {band: int(np.sum(bands == band)) for band in RISK_BANDS},
        "churn_rate_per_band": {band: round(float(actual[bands == band].mean()), DECIMALS)
                                for band in RISK_BANDS},
    }
    return scores, summary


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

    # Task 1: split and lazy baseline (written below, once Task 4 has added the SMOTE counts)
    baseline = split_and_baseline(X_train, X_test, y_train, y_test)

    # Task 2: hunt for leakage (every later task uses the clean feature set only)
    scan = leakage_scan(df, y)
    write_csv(scan, LEAKAGE_SCAN_PATH)
    print(f"Wrote {LEAKAGE_SCAN_PATH}")
    print(scan.to_string(index=False))
    comparison = leakage_model_comparison(df, X, y, X_train, X_test, y_train, y_test)
    write_csv(comparison, LEAKAGE_MODELS_PATH)
    print(f"Wrote {LEAKAGE_MODELS_PATH}")
    print(comparison.to_string(index=False))

    # Task 3: compare 16 model families with cross-validation (training rows only)
    models = compare_models(X_train, y_train)
    write_csv(models, MODEL_COMPARISON_PATH)
    print(f"Wrote {MODEL_COMPARISON_PATH}")
    print(models[["model", "cv_f1_mean", "cv_auc_mean", "cv_auc_low", "cv_auc_high",
                  "cv_accuracy_mean", "train_accuracy_mean", "fit_seconds_mean"]].to_string(index=False))

    # Task 4: handle the class imbalance three ways
    imbalance, smote_counts = imbalance_comparison(X_train, X_test, y_train, y_test)
    write_csv(imbalance, IMBALANCE_PATH)
    print(f"Wrote {IMBALANCE_PATH}")
    print(imbalance.to_string(index=False))

    # Task 1 + Task 4: the split, the lazy baseline and the training rows after SMOTE
    baseline.update(smote_counts)
    write_json(baseline, SPLIT_BASELINE_PATH)
    print(f"Wrote {SPLIT_BASELINE_PATH}")
    for key, value in baseline.items():
        print(f"  {key}: {value}")

    # Task 5: choose the outreach threshold by rupees (plain logistic regression, test rows)
    lr_model, test_probability = plain_lr_test_probabilities(X_train, X_test, y_train)
    table, chosen, doubled, tradeoff = choose_threshold(test_probability, y_test)
    write_csv(table, THRESHOLD_TABLE_PATH)
    write_json(chosen, CHOSEN_THRESHOLD_PATH)
    write_csv(doubled, THRESHOLD_DOUBLED_PATH)
    write_json(tradeoff, THRESHOLD_TRADEOFF_PATH)
    print(f"Wrote {THRESHOLD_TABLE_PATH}, {CHOSEN_THRESHOLD_PATH}, {THRESHOLD_DOUBLED_PATH}, "
          f"{THRESHOLD_TRADEOFF_PATH}")
    print(table.to_string(index=False))
    for key, value in chosen.items():
        print(f"  {key}: {value}")
    print(f"  doubled contact cost: best threshold {tradeoff['best_threshold_at_doubled_cost']} "
          f"(INR {tradeoff['net_value_at_doubled_cost_inr']:,.0f})")

    # Task 6: read the model and score everyone at the chosen threshold T (from Task 5's code)
    coefficients = lr_coefficients(lr_model, X.columns)
    write_csv(coefficients, COEFFICIENTS_PATH)
    print(f"Wrote {COEFFICIENTS_PATH}")
    print(coefficients.to_string(index=False))
    scores, summary = score_everyone(df, X, y, threshold=chosen["threshold"])
    write_csv(scores, CHURN_SCORES_PATH)
    write_json(summary, CHURN_SUMMARY_PATH)
    print(f"Wrote {CHURN_SCORES_PATH} ({len(scores)} subscribers) and {CHURN_SUMMARY_PATH}")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()