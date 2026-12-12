# Airtel Care and Retention Desk: Churn Model and Grounded Care Assistant

A capstone that builds and evaluates a churn model and a grounded care assistant for a telecom care team, with measured outcomes and documented trade-offs. Every number below is written by committed code into a committed file under `outputs/`.

> **Note:** All data is synthetic, produced by `generate_data.py`; no real subscriber, ticket, plan or policy is used. The paginated ticket service is replaced by `mock_api.py`, and the language and embedding models by `mock_llm.py`. Everything runs offline with no API key.

---

## How to Run

Run every command from the repository root, in this order. **Python 3.12 or newer** is required.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Part A: ingest, validate and clean
python generate_data.py          # prints 2450 3582 8 30 16 40 14 and writes the eight files in data/
python part_a_ingest.py          # fetches the tickets -> outputs/ingest_report.json
python part_a_clean.py           # audit, clean files, rejected rows, clean log, imputation experiment
python schema_check.py           # validates raw and clean records -> outputs/validation_report.csv
```

---

## Part A: Ingest, Validate and Clean

| Output file | What it shows |
| :--- | :--- |
| `outputs/ingest_report.json` | 3,594 rows fetched in 83 calls, 12 repeated tickets removed (3,582 unique), 9 rate-limited calls and 1 timeout retried, 19 simulated seconds of waiting, a missing token answered 401 and not retried |
| `outputs/audit_report.csv` | The 14 problems found in the raw subscriber export (2,450 rows) |
| `outputs/validation_report.csv` | 1,255 raw rows break at least one schema rule; 0 clean rows do |
| `data/clean/subscribers.csv` | 2,388 clean subscribers, 19 columns |
| `data/clean/tickets.csv`, `data/clean/monthly_usage.csv` | 3,568 tickets and 14,328 usage rows that belong to clean subscribers |
| `outputs/rejected_rows.csv` | 98 rejected records: 12 subscribers (5 missing plan, 7 unknown plan), 14 tickets, 72 usage rows |
| `outputs/clean_log.json` | Counts of every cleaning action, and two equal SHA-256 hashes from two full runs |
| `outputs/imputation_experiment.csv`, `outputs/imputation_cost.json` | What each way of filling missing charges costs in rupees |

### A-1. The three audit findings that would distort a churn model most

The three findings that would distort a churn model most all come from `outputs/audit_report.csv`:

1. **Unusable tenure values (96 rows):** `missing_tenure_months` is 90 and `tenure_out_of_range` is 6 (values such as `999` and `−4`). Tenure is one of the strongest churn signals, so dropping those rows would bias the sample, and keeping a value like `999` would drag the model's tenure effect.
2. **Fragmented contract categories:** `contract_distinct_raw` is 13 for only three real contract types, so encoding contract as it arrives would split one contract type into several fake categories and dilute one of the strongest predictors.
3. **Duplicate subscriber records (50 rows):** `exact_duplicate_rows` is 30 and `key_duplicate_rows_after_exact` is 20. 50 subscribers would be counted twice, the 20 stale copies carry older, higher charges, and a duplicate could land in both the training and the test split and inflate the measured performance.

### A-2. Trade-off: how to fill missing monthly charges

I fill a missing or invalid `monthly_charges_inr` with the median charge of the same plan (`plan_median`). On 200 known charges hidden at random (`random.Random(7)`), `plan_median` misses the true charge by **INR 50.25** on average, against **INR 187.15** for the global median and **INR 194.38** for the global mean (`outputs/imputation_experiment.csv`).

A wrong choice would therefore have cost **INR 136.90** (global median) to **INR 144.13** (global mean) of extra error per subscriber, or **INR 9,309.20** to **INR 9,800.84** of extra error across the 68 charges that were actually imputed (`outputs/imputation_cost.json`). Plan median wins because a subscriber's charge is set mainly by their plan price. The rejected global median would be the better choice when `plan_id` itself is missing or unreliable, or for a plan with only a handful of subscribers, where a plan median rests on too few values to be stable.

---

## Trade-off Ledger

| Answer | Alternatives compared | Measured numbers and file | Choice | What it costs |
| :--- | :--- | :--- | :--- | :--- |
| **A-2** | Fill missing charges with the global mean, the global median or the plan median | MAE INR 194.38 / 187.15 / 50.25 (`outputs/imputation_experiment.csv`); extra error INR 136.90 to 144.13 per subscriber with a global fill (`outputs/imputation_cost.json`) | **Plan median** | Relies on `plan_id` being correct; a plan with few subscribers gives an unstable median; the medians must be recomputed when plan prices change |

---

## Assumptions

Where the brief left a detail open, Part A makes these choices:

* `fetch_all()` returns the rows exactly as delivered (3,594) together with its stats; repeated `ticket_id` values are removed by a separate `drop_duplicate_tickets()`, and the report shows both counts.
* The missing-token check goes through the same page-handling function as `fetch_all()`; `"retried"` is measured from the mock service's own call counter.
* Validation runs as its own command (`python schema_check.py`) after `part_a_clean.py`, because its clean stage needs the cleaned file.
* `created_at` is parsed and written back in its original ISO form (`2026-08-02T08:01:00`).
* Boolean columns in CSV files are written as `True`/`False`; JSON files use `true`/`false`.
* The tenure and support-call medians used for imputation are whole numbers (`30` and `1`), so the integer columns stay integers without rounding.
* `outputs/imputation_cost.json` is an extra file, not named in the brief, so that the rupee cost quoted in A-2 is written by code rather than typed by hand.
