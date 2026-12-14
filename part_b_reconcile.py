import os
import shutil

import pandas as pd

Q09_PATH = os.path.join("outputs", "sql_q09_features.csv")
FEATURES_PATH = os.path.join("outputs", "subscriber_features.csv")

FEATURE_COLUMNS = ["subscriber_id", "line", "contract", "tenure_months", "monthly_charges_inr",
                   "support_calls_30d", "autopay", "tickets_90d", "avg_resolution_hours",
                   "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb",
                   "cancellation_reason", "retention_offer_declined", "churned"]


# ---------------------------------------------------------------- Task 3: feature table

def publish_feature_table(src=Q09_PATH, dst=FEATURES_PATH):
    
    if not os.path.exists(src):
        raise FileNotFoundError(f"{src} not found: run python run_queries.py first")
    features = pd.read_csv(src, dtype={"subscriber_id": str})
    if list(features.columns) != FEATURE_COLUMNS:
        raise ValueError(f"{src} does not have the 15 feature columns in order")
    if not features["subscriber_id"].is_monotonic_increasing:
        raise ValueError(f"{src} is not ordered by subscriber_id")
    shutil.copyfile(src, dst)
    return features


def main():
    features = publish_feature_table()
    print(f"Copied {Q09_PATH} -> {FEATURES_PATH} ({len(features)} rows, {features.shape[1]} columns)")
    # Task 4 (pandas / DuckDB reconciliation and engine timings) will be called from here.


if __name__ == "__main__":
    main()
