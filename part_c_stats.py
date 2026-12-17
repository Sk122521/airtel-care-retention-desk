"""Part C: statistical evidence on ticket resolution times.

"Closed tickets" are the rows of data/clean/tickets.csv with a non-empty resolution_hours
(3,492 rows, kept in the file's row order). Every statistic uses them unless a task says otherwise.

This file grows over four tasks:
  * Task 1: describe resolution_hours and flag outliers  -> outputs/descriptives.csv,
                                                             outputs/outliers.csv
  * Task 2: sampling and the central limit theorem        -> outputs/sampling.csv,
                                                             outputs/clt.json
  * Task 3: five hypothesis tests                          -> outputs/hypothesis_tests.csv
  * Task 4: confidence intervals and error rates           -> outputs/confidence_intervals.csv,
                                                             outputs/error_rates.csv
  * README support: the derived numbers quoted in C-1, C-2 and C-4 -> outputs/part_c_summary.json

Run from the repository root:  python part_c_stats.py
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

TICKETS_PATH = os.path.join("data", "clean", "tickets.csv")
DESCRIPTIVES_PATH = os.path.join("outputs", "descriptives.csv")
OUTLIERS_PATH = os.path.join("outputs", "outliers.csv")
SAMPLING_PATH = os.path.join("outputs", "sampling.csv")
CLT_PATH = os.path.join("outputs", "clt.json")
AGENTS_PATH = os.path.join("data", "agents.csv")
HYPOTHESIS_PATH = os.path.join("outputs", "hypothesis_tests.csv")
CI_PATH = os.path.join("outputs", "confidence_intervals.csv")
ERROR_RATES_PATH = os.path.join("outputs", "error_rates.csv")
SUMMARY_PATH = os.path.join("outputs", "part_c_summary.json")

IQR_MULTIPLIERS = [1.0, 1.5, 3.0]
Z_THRESHOLD = 3
DECIMALS = 4          # values are written with 4 decimals; the brief compares them within 0.01

SAMPLE_SIZE = 400     # Task 2 samples
SAMPLE_SEED = 7       # random_state for the simple random and stratified samples
CLT_SEED = 42         # np.random.default_rng(42)
CLT_SAMPLES = 500     # number of samples drawn for the CLT
CLT_SAMPLE_SIZE = 50  # size of each CLT sample, drawn with replacement

ALPHA = 0.05                                          # significance level for all five tests
H0_MEAN_HOURS = 24                                    # T1: the promised mean resolution time
METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]   # T4, T5 and the intervals

CONFIDENCE = 0.95                                     # 95% confidence intervals
ERROR_RATE_SEED = 11                                  # np.random.default_rng(11), fresh per scenario
ERROR_RATE_STUDIES = 2000                             # simulated studies per scenario
ERROR_RATE_SCENARIOS = [(24, 40), (28, 40), (24, 160), (28, 160)]   # (true_mean, sample_size)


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


# ================================================================ Task 2: sampling

def draw_samples(closed):
    """The three samples of about 400 closed tickets, exactly as the brief defines them."""
    srs = closed.sample(SAMPLE_SIZE, random_state=SAMPLE_SEED)
    stratified = closed.groupby("city", group_keys=False).sample(
        frac=SAMPLE_SIZE / len(closed), random_state=SAMPLE_SEED)
    convenience = closed.sort_values(["city", "ticket_id"]).head(SAMPLE_SIZE)
    return {"srs": srs, "stratified": stratified, "convenience": convenience}


def city_tvd(sample, population):
    """Total variation distance between the sample's and the population's city shares:
    half the sum of the absolute differences, over every city of the population."""
    pop_share = population["city"].value_counts(normalize=True)
    sample_share = sample["city"].value_counts(normalize=True).reindex(pop_share.index, fill_value=0.0)
    return 0.5 * float((sample_share - pop_share).abs().sum())


def sampling_rows(closed):
    """method, n, mean_error, city_tvd for srs, stratified and convenience."""
    population_mean = closed["resolution_hours"].mean()
    rows = []
    for method, sample in draw_samples(closed).items():
        mean_error = abs(sample["resolution_hours"].mean() - population_mean)
        rows.append((method, len(sample), round(float(mean_error), DECIMALS),
                     round(city_tvd(sample, closed), DECIMALS)))
    return rows


def write_sampling(rows, path=SAMPLING_PATH):
    write_rows(rows, ["method", "n", "mean_error", "city_tvd"], path)


# ================================================================ Task 2: central limit theorem

def central_limit_theorem(hours):
    """500 samples of 50 drawn with replacement from the closed resolution_hours (in the row
    order of data/clean/tickets.csv) with np.random.default_rng(42), one rng.choice per sample.
    Compares the spread of the 500 sample means with the theoretical standard error."""
    values = hours.to_numpy()
    rng = np.random.default_rng(CLT_SEED)
    means = np.array([rng.choice(values, size=CLT_SAMPLE_SIZE, replace=True).mean()
                      for _ in range(CLT_SAMPLES)])
    empirical_sd = float(np.std(means, ddof=1))                 # sample SD of the 500 means
    theoretical_se = float(np.std(values, ddof=0) / np.sqrt(CLT_SAMPLE_SIZE))
    return {
        "empirical_sd_of_means": round(empirical_sd, DECIMALS),
        "theoretical_se": round(theoretical_se, DECIMALS),
        "ratio": round(empirical_sd / theoretical_se, DECIMALS),
        "skew_of_means": round(float(pd.Series(means).skew()), DECIMALS),
        "skew_of_population": round(float(hours.skew()), DECIMALS),
    }


def write_clt(result, path=CLT_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


# ================================================================ Task 3: hypothesis tests
# The t statistics are computed from their formulas with NumPy; SciPy gives the p-values
# (from the t distribution) and runs the F test (ANOVA) and the chi-square test.

def two_sided_t_p_value(t_stat, df):
    """P(|T| >= |t|) for a t distribution with df degrees of freedom."""
    return float(2 * stats.t.sf(abs(t_stat), df))


def decision(p_value):
    return "reject_H0" if p_value < ALPHA else "fail_to_reject_H0"


def test_one_sample(hours, mu0=H0_MEAN_HOURS):
    """T1. H0: the mean resolution time is 24 hours (two-sided).
    t = (mean - 24) / (s / sqrt(n)), df = n - 1."""
    x = hours.to_numpy()
    n = len(x)
    t_stat = (x.mean() - mu0) / (x.std(ddof=1) / np.sqrt(n))
    df = n - 1
    return t_stat, df, two_sided_t_p_value(t_stat, df)


def test_weekday_weekend(closed):
    """T2. H0: weekday and weekend tickets have the same mean resolution time.
    t = (mean_weekday - mean_weekend) / sqrt(s1^2/n1 + s2^2/n2), with df = n1 + n2 - 2:
    the Welch standard error with n1 + n2 - 2 degrees of freedom, a deliberate simplification
    the brief asks for (not the Welch-Satterthwaite degrees of freedom)."""
    weekday = pd.to_datetime(closed["created_at"]).dt.dayofweek < 5      # Monday=0 ... Friday=4
    x1 = closed.loc[weekday, "resolution_hours"].to_numpy()
    x2 = closed.loc[~weekday, "resolution_hours"].to_numpy()
    n1, n2 = len(x1), len(x2)
    se = np.sqrt(x1.var(ddof=1) / n1 + x2.var(ddof=1) / n2)
    t_stat = (x1.mean() - x2.mean()) / se
    df = n1 + n2 - 2
    return t_stat, df, two_sided_t_p_value(t_stat, df)


def test_paired_agents(agents):
    """T3. H0: the mean of hours_before - hours_after over the 30 agents is 0.
    Paired: the same agent is measured before and after the playbook training.
    t = mean(d) / (s_d / sqrt(n)), df = n - 1."""
    d = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    n = len(d)
    t_stat = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    df = n - 1
    return t_stat, df, two_sided_t_p_value(t_stat, df)


def test_anova_cities(closed):
    """T4. H0: the four metro cities have the same mean resolution time (one-way ANOVA).
    The test has two degrees of freedom; the CSV holds the between-groups value, k - 1 = 3."""
    groups = [closed.loc[closed["city"] == c, "resolution_hours"] for c in METRO_CITIES]
    f_stat, p_value = stats.f_oneway(*groups)
    df_between = len(METRO_CITIES) - 1
    return float(f_stat), df_between, float(p_value)


def test_chi_square_city_channel(closed):
    """T5. H0: the channel mix does not depend on the city (chi-square test of independence)
    on the closed tickets of the four metro cities."""
    metro = closed[closed["city"].isin(METRO_CITIES)]
    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p_value, dof, _expected = stats.chi2_contingency(table)
    return float(chi2), int(dof), float(p_value)


def hypothesis_rows(closed, agents):
    tests = [
        ("T1", "one-sample t: mean resolution time of closed tickets = 24 hours (two-sided)",
         test_one_sample(closed["resolution_hours"])),
        ("T2", "two-sample t: weekday vs weekend mean resolution time (Welch SE, df = n1 + n2 - 2)",
         test_weekday_weekend(closed)),
        ("T3", "paired t: agents' hours_before - hours_after has mean 0 (30 agents)",
         test_paired_agents(agents)),
        ("T4", "one-way ANOVA: equal mean resolution time in Bengaluru, Delhi, Hyderabad, Mumbai "
               "(df between groups)",
         test_anova_cities(closed)),
        ("T5", "chi-square test of independence: channel mix vs city (4 metro cities)",
         test_chi_square_city_channel(closed)),
    ]
    rows = []
    for test_id, description, (statistic, df, p_value) in tests:
        # p-values are kept at full precision: several are far below 1e-6.
        rows.append((test_id, description, round(float(statistic), DECIMALS), int(df), p_value,
                     decision(p_value)))
    return rows


def write_hypothesis_tests(rows, path=HYPOTHESIS_PATH):
    write_rows(rows, ["test_id", "description", "statistic", "df", "p_value", "decision"], path)


# ================================================================ Task 4: confidence intervals

def confidence_interval_rows(closed, cities=METRO_CITIES, confidence=CONFIDENCE):
    """95% interval mean +/- t x s / sqrt(n) for each metro city's closed tickets,
    with t = the t distribution's 0.975 quantile at n - 1 degrees of freedom."""
    rows = []
    for city in cities:
        x = closed.loc[closed["city"] == city, "resolution_hours"].to_numpy()
        n = len(x)
        mean = x.mean()
        t_crit = stats.t.ppf(1 - (1 - confidence) / 2, n - 1)     # 0.975 quantile
        half_width = t_crit * x.std(ddof=1) / np.sqrt(n)
        rows.append((city, n, round(float(mean), DECIMALS),
                     round(float(mean - half_width), DECIMALS),
                     round(float(mean + half_width), DECIMALS)))
    return rows


def write_confidence_intervals(rows, path=CI_PATH):
    write_rows(rows, ["city", "n", "mean", "ci_low", "ci_high"], path)


# ================================================================ Task 4: error rates

def rejection_rate(values, true_mean, sample_size, studies=ERROR_RATE_STUDIES,
                   seed=ERROR_RATE_SEED, mu0=H0_MEAN_HOURS):
    """Simulate `studies` one-sample t-tests of H0: mean = 24 and return the share that reject.

    The population is the closed-ticket resolution_hours (row order of data/clean/tickets.csv)
    shifted so that its mean equals true_mean. Each study draws sample_size values with
    replacement from a generator np.random.default_rng(11) created fresh for this scenario, and
    rejects when |t| exceeds the 5% two-sided critical value t(0.975, n - 1).
      true_mean = 24 -> H0 is true, so the rejection rate is the Type I error rate.
      true_mean = 28 -> H0 is false, so the rejection rate is the power (1 - Type II rate).
    """
    population = values - values.mean() + true_mean
    rng = np.random.default_rng(seed)                       # fresh generator for each scenario
    t_crit = stats.t.ppf(1 - ALPHA / 2, sample_size - 1)
    rejections = 0
    for _ in range(studies):
        sample = rng.choice(population, size=sample_size, replace=True)
        t_stat = (sample.mean() - mu0) / (sample.std(ddof=1) / np.sqrt(sample_size))
        if abs(t_stat) > t_crit:
            rejections += 1
    return rejections / studies


def error_rate_rows(hours):
    values = hours.to_numpy()
    return [(true_mean, n, rejection_rate(values, true_mean, n))
            for true_mean, n in ERROR_RATE_SCENARIOS]


def write_error_rates(rows, path=ERROR_RATES_PATH):
    write_rows(rows, ["true_mean", "sample_size", "rejection_rate"], path)


# ================================================================ README support numbers
# Numbers the README answers quote that are not a column of the brief's files. They are written
# here by code so that nothing in README.md is typed by hand.

CHOSEN_OUTLIER_RULE = ("iqr", 1.5)    # the rule recommended in README C-4


def part_c_summary(closed, agents, stats_, outlier_rows, error_rates):
    hours = closed["resolution_hours"]
    weekday = pd.to_datetime(closed["created_at"]).dt.dayofweek < 5
    q1, q3 = stats_["q1"], stats_["q3"]
    iqr = q3 - q1

    # C-4: outlier rules, their thresholds in hours and how they compare with the chosen rule
    counts = {(m, float(k)): c for m, k, c in outlier_rows}
    chosen = counts[(CHOSEN_OUTLIER_RULE[0], float(CHOSEN_OUTLIER_RULE[1]))]
    rules = {}
    for method, k, count in outlier_rows:
        if method == "iqr":
            threshold = q3 + k * iqr
        else:
            threshold = stats_["mean"] + k * stats_["std_population"]
        rules[f"{method}_{k}"] = {
            "tickets_flagged": count,
            "threshold_hours": round(float(threshold), 2),
            "share_of_closed_tickets_pct": round(100 * count / len(hours), 2),
            "difference_vs_chosen_rule": count - chosen,
        }

    # C-2: Type I error, power and Type II error from the simulated studies
    rates = {(tm, n): r for tm, n, r in error_rates}
    small, large = ERROR_RATE_SCENARIOS[0][1], ERROR_RATE_SCENARIOS[2][1]
    error_tradeoff = {
        "type_i_error_rate_n40": rates[(24, small)],
        "type_i_error_rate_n160": rates[(24, large)],
        "power_at_true_mean_28_n40": rates[(28, small)],
        "power_at_true_mean_28_n160": rates[(28, large)],
        "type_ii_error_rate_n40": round(1 - rates[(28, small)], 4),
        "type_ii_error_rate_n160": round(1 - rates[(28, large)], 4),
        "extra_tickets_to_review_per_study": large - small,
        "review_work_multiple": large / small,
        "extra_tickets_over_all_simulated_studies": (large - small) * ERROR_RATE_STUDIES,
    }

    # C-1: plain-language figures behind T2 and T3
    d = agents["hours_before"] - agents["hours_after"]
    tests_detail = {
        "t1_mean_hours": round(float(hours.mean()), 2),
        "t1_gap_vs_24_hours": round(float(hours.mean() - H0_MEAN_HOURS), 2),
        "t2_weekday_tickets": int(weekday.sum()),
        "t2_weekend_tickets": int((~weekday).sum()),
        "t2_weekday_mean_hours": round(float(hours[weekday].mean()), 2),
        "t2_weekend_mean_hours": round(float(hours[~weekday].mean()), 2),
        "t3_agents": int(len(d)),
        "t3_mean_hours_saved_after_training": round(float(d.mean()), 2),
        "t3_agents_who_got_faster": int((d > 0).sum()),
    }
    return {"chosen_outlier_rule": f"{CHOSEN_OUTLIER_RULE[0]}_{CHOSEN_OUTLIER_RULE[1]}",
            "outlier_rules": rules, "error_tradeoff": error_tradeoff, "tests_detail": tests_detail}


def write_summary(summary, path=SUMMARY_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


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

    # Task 2: sampling and the central limit theorem
    samples = sampling_rows(closed)
    write_sampling(samples)
    print(f"Wrote {SAMPLING_PATH}")
    for method, n, mean_error, tvd in samples:
        print(f"  {method}: n={n} mean_error={mean_error} city_tvd={tvd}")
    clt = central_limit_theorem(hours)
    write_clt(clt)
    print(f"Wrote {CLT_PATH}")
    for key, value in clt.items():
        print(f"  {key}: {value}")

    # Task 3: five hypothesis tests at alpha = 0.05
    agents = pd.read_csv(AGENTS_PATH)
    tests = hypothesis_rows(closed, agents)
    write_hypothesis_tests(tests)
    print(f"Wrote {HYPOTHESIS_PATH}")
    for test_id, _desc, statistic, df, p_value, result in tests:
        print(f"  {test_id}: statistic={statistic} df={df} p={p_value:.3g} {result}")

    # Task 4: confidence intervals and error rates
    intervals = confidence_interval_rows(closed)
    write_confidence_intervals(intervals)
    print(f"Wrote {CI_PATH}")
    for city, n, mean, low, high in intervals:
        print(f"  {city}: n={n} mean={mean} 95% CI [{low}, {high}]")
    error_rates = error_rate_rows(hours)
    write_error_rates(error_rates)
    print(f"Wrote {ERROR_RATES_PATH}")
    for true_mean, n, rate in error_rates:
        kind = "Type I error rate" if true_mean == H0_MEAN_HOURS else "power"
        print(f"  true mean {true_mean}, n={n}: rejection rate {rate} ({kind})")

    # README support numbers (C-1, C-2, C-4)
    write_summary(part_c_summary(closed, agents, stats, outlier_rows, error_rates))
    print(f"Wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()