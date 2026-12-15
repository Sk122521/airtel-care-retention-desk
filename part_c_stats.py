
import os

import pandas as pd

TICKETS_PATH = os.path.join("data", "clean", "tickets.csv")
DESCRIPTIVES_PATH = os.path.join("outputs", "descriptives.csv")
OUTLIERS_PATH = os.path.join("outputs", "outliers.csv")

IQR_MULTIPLIERS = [1.0, 1.5, 3.0]
Z_THRESHOLD = 3
DECIMALS = 4          # values are written with 4 decimals; the brief compares them within 0.01


# ================================================================ shared input

def load_closed_tickets(path=TICKETS_PATH):
    """The closed tickets: rows with a non-empty resolution_hours, in the file's row order
    (never sorted: Task 2's samples and Task 4's simulations depend on this order)."""
    tickets = pd.read_csv(path)
    closed = tickets[tickets["resolution_hours"].notna()].reset_index(drop=True)
    return closed


def write_rows(rows, columns, path):
    """Write rows as a CSV. dtype=object keeps whole numbers such as n = 3492 as integers."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows, columns=columns, dtype=object).to_csv(path, index=False)


# ================================================================ Task 1: describe

def describe(hours):
    """n, mean, median, sample and population standard deviation, skew, Q1 and Q3.
    std_sample divides by n - 1 (ddof=1), std_population by n (ddof=0); skew is pandas' skew()."""
    return {
        "n": int(hours.count()),
        "mean": hours.mean(),
        "median": hours.median(),
        "std_sample": hours.std(ddof=1),
        "std_population": hours.std(ddof=0),
        "skew": hours.skew(),
        "q1": hours.quantile(0.25),
        "q3": hours.quantile(0.75),
    }


def write_descriptives(stats, path=DESCRIPTIVES_PATH):
    rows = [(metric, value if metric == "n" else round(float(value), DECIMALS))
            for metric, value in stats.items()]
    write_rows(rows, ["metric", "value"], path)


# ================================================================ Task 1: outliers

def count_outliers(hours, stats):
    """IQR rule: values above Q3 + k x IQR for k = 1.0, 1.5, 3.0.
    z-score rule: values whose absolute z-score, computed with the POPULATION standard
    deviation, exceeds 3. Returns (rows, lowest_lower_fence_count)."""
    q1, q3 = stats["q1"], stats["q3"]
    iqr = q3 - q1
    rows = []
    below_lower_fence = 0
    for k in IQR_MULTIPLIERS:
        upper_fence = q3 + k * iqr
        lower_fence = q1 - k * iqr
        rows.append(("iqr", k, int((hours > upper_fence).sum())))
        below_lower_fence += int((hours < lower_fence).sum())

    z = (hours - stats["mean"]) / stats["std_population"]
    rows.append(("zscore", Z_THRESHOLD, int((z.abs() > Z_THRESHOLD).sum())))
    return rows, below_lower_fence


def write_outliers(rows, path=OUTLIERS_PATH):
    write_rows(rows, ["method", "parameter", "count"], path)


# ================================================================ run

def main():
    closed = load_closed_tickets()
    hours = closed["resolution_hours"]

    # Task 1: describe and flag outliers
    stats = describe(hours)
    write_descriptives(stats)
    outlier_rows, below = count_outliers(hours, stats)
    if below:
        # The brief states that no value falls below the lower fence; check it, do not assume it.
        print(f"Warning: {below} values fall below a lower fence; only the upper side is counted.")
    write_outliers(outlier_rows)

    print(f"Closed tickets: {stats['n']}")
    print(f"Wrote {DESCRIPTIVES_PATH}")
    for metric, value in stats.items():
        print(f"  {metric}: {value if metric == 'n' else round(float(value), DECIMALS)}")
    print(f"Wrote {OUTLIERS_PATH}")
    for method, parameter, count in outlier_rows:
        print(f"  {method} {parameter}: {count}")

    # Task 2 (sampling and CLT), Task 3 (hypothesis tests) and Task 4 (intervals and error
    # rates) will be called from here.


if __name__ == "__main__":
    main()