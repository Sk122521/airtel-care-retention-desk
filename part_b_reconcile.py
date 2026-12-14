import os
import re
import shutil
import statistics
import time

import duckdb
import numpy as np
import pandas as pd

from build_db import connect          # every SQLite connection runs PRAGMA foreign_keys = ON

QUERIES_PATH = "queries.sql"
Q09_PATH = os.path.join("outputs", "sql_q09_features.csv")
FEATURES_PATH = os.path.join("outputs", "subscriber_features.csv")
RECONCILIATION_PATH = os.path.join("outputs", "sql_pandas_reconciliation.csv")
Q01_UNPAGED_PATH = os.path.join("outputs", "q01_unpaged_rows.txt")
ENGINE_COMPARISON_PATH = os.path.join("outputs", "engine_comparison.csv")

FEATURE_COLUMNS = ["subscriber_id", "line", "contract", "tenure_months", "monthly_charges_inr",
                   "support_calls_30d", "autopay", "tickets_90d", "avg_resolution_hours",
                   "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb",
                   "cancellation_reason", "retention_offer_declined", "churned"]

TOLERANCE = 0.01 + 1e-9      # 0.01 plus room for floating-point error (see the comment at the top)
TIMING_REPEATS = 5           # each timing is the median of 5 runs; the seconds are informational


# ================================================================ Task 3: feature table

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


# ================================================================ Task 4: inputs

def read_named_queries(path=QUERIES_PATH):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def read_tables():
    con = connect()
    try:
        return {table: pd.read_sql_query(f"SELECT * FROM {table}", con)
                for table in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]}
    finally:
        con.close()


def read_sql_answer(name):
    """The committed SQL answer that the reviewer reads: outputs/sql_<name>.csv."""
    return pd.read_csv(os.path.join("outputs", f"sql_{name}.csv"))


# ================================================================ Task 4: pandas versions

def pandas_q02(t):
    """Per plan: subscribers, average charges, churn rate in percent (groupby + merge)."""
    df = t["subscribers"].merge(t["plans"], on="plan_id", how="inner")
    out = (df.groupby("plan_id")
             .agg(subscribers=("subscriber_id", "count"),
                  avg_charges_inr=("monthly_charges_inr", "mean"),
                  churn_rate_pct=("churned", "mean"))
             .reset_index())
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = (out["churn_rate_pct"] * 100).round(2)
    return out.sort_values("plan_id").reset_index(drop=True)


def pandas_q03(t):
    """Every plan with its subscriber count, the unused plan included (left merge)."""
    df = t["plans"][["plan_id", "plan_name"]].merge(
        t["subscribers"][["subscriber_id", "plan_id"]], on="plan_id", how="left")
    out = (df.groupby(["plan_id", "plan_name"])["subscriber_id"].count()    # count skips NaN
             .reset_index(name="subscribers"))
    return out.sort_values("plan_id").reset_index(drop=True)


def pandas_q05(t):
    """Billing-or-router subscribers counted four ways, with Python sets."""
    tickets = t["tickets"]
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(t):
    """Top 3 subscribers by charges per city with row number, rank, dense rank and city average
    (sort + cumcount for ROW_NUMBER, rank(method=...) for RANK / DENSE_RANK)."""
    df = t["subscribers"][["city", "subscriber_id", "monthly_charges_inr"]].copy()
    df = df.sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                        ascending=[True, False, True]).reset_index(drop=True)
    by_city = df.groupby("city")["monthly_charges_inr"]
    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = by_city.rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = by_city.rank(method="dense", ascending=False).astype(int)
    df["city_avg_charges_inr"] = by_city.transform("mean").round(2)    # over the whole city
    out = df[df["row_num"] <= 3]
    return out.sort_values(["city", "row_num"]).reset_index(drop=True)


def pandas_q08(t):
    """October usage, September usage, % change and 3-month moving average (shift + rolling)."""
    df = t["monthly_usage"].sort_values(["subscriber_id", "month"]).reset_index(drop=True)
    grouped = df.groupby("subscriber_id")["data_gb"]
    df["usage_sep_gb"] = grouped.shift(1)
    df["usage_3m_avg_gb"] = grouped.transform(lambda s: s.rolling(3, min_periods=1).mean()).round(2)
    df["usage_change_pct"] = (100 * (df["data_gb"] - df["usage_sep_gb"]) / df["usage_sep_gb"]).round(2)
    out = df[df["month"] == "2026-10"].rename(columns={"data_gb": "usage_oct_gb"})
    out = out[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]
    return out.sort_values("subscriber_id").reset_index(drop=True)


PANDAS_VERSIONS = {"q02_plan_summary": pandas_q02, "q03_plan_leftjoin": pandas_q03,
                   "q05_set_operations": pandas_q05, "q07_top_per_city": pandas_q07,
                   "q08_usage_trend": pandas_q08}

# Columns that identify a row, used to line the two results up before comparing.
SORT_KEYS = {"q02_plan_summary": ["plan_id"], "q03_plan_leftjoin": ["plan_id"],
             "q05_set_operations": [], "q07_top_per_city": ["city", "row_num"],
             "q08_usage_trend": ["subscriber_id"]}


# ================================================================ Task 4: DuckDB version

def duckdb_query(sql, tables):
    """Run the same SQL text in DuckDB directly on the pandas DataFrames. duckdb.sql() finds a
    table by the name of a local DataFrame variable, so each table gets its own variable here."""
    plans = tables["plans"]                     # noqa: F841  (read by DuckDB by name)
    subscribers = tables["subscribers"]         # noqa: F841
    agents = tables["agents"]                   # noqa: F841
    tickets = tables["tickets"]                 # noqa: F841
    monthly_usage = tables["monthly_usage"]     # noqa: F841
    return duckdb.sql(sql).df()


# ================================================================ Task 4: comparison

def frames_match(sql_df, other_df, keys):
    """Same columns, same number of rows, and every value equal: numbers within TOLERANCE
    (np.isclose with atol=0.01 + 1e-9, rtol=0), text exactly."""
    if list(sql_df.columns) != list(other_df.columns) or len(sql_df) != len(other_df):
        return False
    if keys:
        sql_df = sql_df.sort_values(keys).reset_index(drop=True)
        other_df = other_df.sort_values(keys).reset_index(drop=True)
    for col in sql_df.columns:
        a, b = sql_df[col], other_df[col]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            if not np.isclose(a.to_numpy(float), b.to_numpy(float),
                              atol=TOLERANCE, rtol=0, equal_nan=True).all():
                return False
        elif not (a.astype(str).to_numpy() == b.astype(str).to_numpy()).all():
            return False
    return True


def reconcile(tables, queries):
    """Five pandas rows (q02, q03, q05, q07, q08) and one DuckDB row (q07)."""
    rows = []
    for name, fn in PANDAS_VERSIONS.items():
        sql_df = read_sql_answer(name)
        other = fn(tables)
        rows.append({"query": name, "engine": "pandas", "rows_sql": len(sql_df),
                     "rows_other": len(other), "match": frames_match(sql_df, other, SORT_KEYS[name])})
    sql_df = read_sql_answer("q07_top_per_city")
    other = duckdb_query(queries["q07_top_per_city"], tables)
    rows.append({"query": "q07_top_per_city", "engine": "duckdb", "rows_sql": len(sql_df),
                 "rows_other": len(other),
                 "match": frames_match(sql_df, other, SORT_KEYS["q07_top_per_city"])})
    return pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"])


# ================================================================ Task 4: q01 without paging

def q01_unpaged_rows(queries):
    """Run the q01 filter without its LIMIT / OFFSET clause and return the number of rows."""
    sql = re.sub(r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", queries["q01_filter"], flags=re.I)
    if "LIMIT" in sql.upper():
        raise ValueError("could not remove LIMIT/OFFSET from q01_filter")
    con = connect()
    try:
        return len(pd.read_sql_query(sql, con))
    finally:
        con.close()


# ================================================================ Task 4: engine timings

def median_seconds(fn, repeats=TIMING_REPEATS):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def time_engines(tables, queries):
    """Seconds for q07 and q08 in SQLite, pandas and DuckDB (median of TIMING_REPEATS runs).
    They are measured on a small table (2,388 subscribers) and are informational only."""
    con = connect()
    try:
        runners = {
            "sqlite": {q: (lambda q=q: pd.read_sql_query(queries[q], con))
                       for q in ["q07_top_per_city", "q08_usage_trend"]},
            "pandas": {"q07_top_per_city": lambda: pandas_q07(tables),
                       "q08_usage_trend": lambda: pandas_q08(tables)},
            "duckdb": {q: (lambda q=q: duckdb_query(queries[q], tables))
                       for q in ["q07_top_per_city", "q08_usage_trend"]},
        }
        rows = [{"engine": engine, "query": query, "seconds": round(median_seconds(fn), 6)}
                for engine, by_query in runners.items() for query, fn in by_query.items()]
    finally:
        con.close()
    return pd.DataFrame(rows, columns=["engine", "query", "seconds"])


# ================================================================ run

def main():
    os.makedirs("outputs", exist_ok=True)

    # Task 3: the feature table for Part D
    features = publish_feature_table()
    print(f"Copied {Q09_PATH} -> {FEATURES_PATH} ({len(features)} rows, {features.shape[1]} columns)")

    # Task 4: reconcile, count, time
    queries = read_named_queries()
    tables = read_tables()

    reconciliation = reconcile(tables, queries)
    reconciliation.to_csv(RECONCILIATION_PATH, index=False)
    print(f"Wrote {RECONCILIATION_PATH}")
    print(reconciliation.to_string(index=False))

    n_unpaged = q01_unpaged_rows(queries)
    with open(Q01_UNPAGED_PATH, "w", encoding="utf-8") as f:
        f.write(f"{n_unpaged}\n")
    print(f"Wrote {Q01_UNPAGED_PATH}: {n_unpaged}")

    timings = time_engines(tables, queries)
    timings.to_csv(ENGINE_COMPARISON_PATH, index=False)
    print(f"Wrote {ENGINE_COMPARISON_PATH}")
    print(timings.to_string(index=False))

    if not reconciliation["match"].all():
        raise SystemExit("Reconciliation failed: at least one engine disagrees with SQL")


if __name__ == "__main__":
    main()