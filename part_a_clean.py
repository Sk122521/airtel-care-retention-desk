import numpy as np
import pandas as pd
import hashlib
import json
import os
import random

from mock_api import MockTicketAPI
from part_a_ingest import drop_duplicates_tickets, fetch_all

AUDIT_PATH = os.path.join("outputs","audit_report.csv")

RAW_SUBSCRIBERS_PATH = os.path.join("data", "raw_subscribers.csv")
PLANS_PATH = os.path.join("data", "plans.csv")
RAW_USAGE_PATH = os.path.join("data", "monthly_usage.csv")

CLEAN_DIR = os.path.join("data", "clean")
CLEAN_SUBSCRIBERS_PATH = os.path.join(CLEAN_DIR, "subscribers.csv")
CLEAN_TICKETS_PATH = os.path.join(CLEAN_DIR, "tickets.csv")
CLEAN_USAGE_PATH = os.path.join(CLEAN_DIR, "monthly_usage.csv")
IMPUTATION_PATH = os.path.join("outputs", "imputation_experiment.csv")

REJECTED_PATH = os.path.join("outputs", "rejected_rows.csv")
CLEAN_LOG_PATH = os.path.join("outputs", "clean_log.json")

MISSING_TOKENS = ["", "NA", "null", "None"]   # "missing" = empty after trimming, or one of these
TENURE_MIN, TENURE_MAX = 1, 72

NUMERIC_COLUMNS = ["tenure_months", "monthly_charges_inr", "support_calls_30d",
                   "total_billed_inr", "retention_offer_declined", "churned"]
IMPUTED_COLUMNS = ["tenure_months", "monthly_charges_inr", "support_calls_30d"]
INTEGER_COLUMNS = ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]

CLEAN_SUBSCRIBER_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
    "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
    "retention_offer_declined", "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid",
]

TICKET_COLUMNS = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority","city", "agent_id", "resolution_hours", "text"]

REJECTED_COLUMNS = ["entity", "record_id", "reason"]

def read_raw_subscribers(path=RAW_SUBSCRIBERS_PATH):
    """Read every column as text and keep placeholders such as NA / null / None visible."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def read_plan_ids(path=PLANS_PATH):
    """The set of valid plan ids from plans.csv (P01 ... P08)."""
    return set(pd.read_csv(path, dtype=str, keep_default_na=False)["plan_id"])


def is_missing(series):
    """True where a value is empty after trimming, or is one of NA, null, None."""
    return series.str.strip().isin(MISSING_TOKENS)



def inspect(raw):
     raw_shape = raw.shape()
     contract_value_counts = raw['contract'].value_counts()
     city_value_counts = raw['city'].value_counts()
     return raw_shape,contract_value_counts,city_value_counts

# def is_missing(col):
#   cleaned = col.dropna().astype(str).str.strip().str.lower()

#   return cleaned.isin(['na','null','none',''])

def build_report(raw,valid_plans):
   return {
       'rows' : len(raw),
       'exact_duplicate_rows' : int(raw.duplicated().sum()),
       'key_duplicate_rows_after_exact' : int(raw.drop_duplicates().duplicated('subscriber_id').sum()),
       'missing_tenure_months' : int(is_missing(raw["tenure_months"]).sum()),
       'missing_monthly_charges_inr' : int(is_missing(raw["monthly_charges_inr"]).sum()),
       'missing_support_calls_30d' : int(is_missing(raw["support_calls_30d"]).sum()),
       'missing_plan_id' : int(is_missing(raw["plan_id"]).sum()),
       'contract_distinct_raw' : int(raw['contract'].nunique()),
       'city_distinct_raw' : int(raw["city"].nunique()),
       'tenure_out_of_range' : int((~(pd.to_numeric(raw['tenure_months'], errors="coerce").between(1,72))).sum() - ((pd.to_numeric(raw['tenure_months'], errors="coerce").isna()) ).sum()),
       'monthly_charges_not_positive': int((pd.to_numeric(raw['monthly_charges_inr'], errors="coerce") <= 0).sum()),
       'billing_total_mismatch' :int(((pd.to_numeric(raw["tenure_months"], errors="coerce").between(1,72)) & (pd.to_numeric(raw['monthly_charges_inr'], errors="coerce") > 0) & (pd.to_numeric(raw['total_billed_inr'],errors='coerce') != pd.to_numeric(raw['tenure_months'],errors='coerce') * pd.to_numeric(raw['monthly_charges_inr'],errors='coerce'))).sum()),
       'unparseable_signup_date' : int((pd.to_datetime(raw['signup_date'], errors='coerce').isna()).sum()),
       'unknown_plan_id' : int((~raw[~(raw["plan_id"].str.strip()=='')]['plan_id'].isin(valid_plans)).sum())
       }

def step1_trim(df):
    """Trim every column and collapse repeated inner spaces."""
    df = df.copy()
    for col in df.columns:
        df[col] = df[col].str.strip().str.replace(r"\s+", " ", regex=True)
    return df

def step2_placeholders_to_missing(df):
    df = df.copy()
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].mask(df[col].isin(MISSING_TOKENS))
    return df

def step3_normalise_text(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["city"] = df["city"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower()
                      .str.replace(" ", "-", regex=False)
                      .replace("mnth-to-month", "month-to-month"))
    return df


def step4_deduplicate(df):
    
    before = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    exact_dropped = before - len(df)

    df["_file_order"] = range(len(df))
    before = len(df)
    kept = (df.sort_values(["last_updated", "_file_order"])
              .drop_duplicates("subscriber_id", keep="last"))
    df = kept.sort_values("_file_order").drop(columns="_file_order").reset_index(drop=True)
    stale_dropped = before - len(df)
    return df, exact_dropped, stale_dropped

def step5_reject_bad_plans(df, plan_ids):
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(plan_ids)
    rejected = []
    for sid, is_missing_plan, is_unknown_plan in zip(df["subscriber_id"], missing, unknown):
        if is_missing_plan:
            rejected.append({"entity": "subscriber", "record_id": sid, "reason": "missing_plan_id"})
        elif is_unknown_plan:
            rejected.append({"entity": "subscriber", "record_id": sid, "reason": "unknown_plan_id"})
    kept = df[~(missing | unknown)].reset_index(drop=True)
    return kept, rejected


def step6_convert_numbers(df):

    df = df.copy()
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df.loc[~df["tenure_months"].between(TENURE_MIN, TENURE_MAX), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan
    return df

def step7_impute(df):
    df = df.copy()
    for col in IMPUTED_COLUMNS:
        df[f"{col}_imputed"] = df[col].isna()
    for col in ["tenure_months", "support_calls_30d"]:
        median = df[col].median()
        if not float(median).is_integer():
            # Integer columns must stay whole numbers; with this data the medians are whole.
            median = round(median)
        df[col] = df[col].fillna(median) 
    plan_median = df.groupby('plan_id')['monthly_charges_inr'].transform('median')      
    df['monthly_charges_inr'] = df['monthly_charges_inr'].fillna(plan_median)

    return df

def step8_signup_dates(df):

    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return df

def step9_billing_mismatch(df):

    df = df.copy()
    usable = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    expected_total = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = usable & (df["total_billed_inr"] != expected_total)
    return df

def step10_finalise(df):

    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for col in INTEGER_COLUMNS:
        df[col] = df[col].astype(int)              # 30, not 30.0
    df["cancellation_reason"] = df["cancellation_reason"].fillna("")
    return df[CLEAN_SUBSCRIBER_COLUMNS].copy()






def clean_subscribers(raw,plan_ids):

    df = step1_trim(raw)
    df = step2_placeholders_to_missing(df)
    df = step3_normalise_text(df)
    df, exact_dropped, stale_dropped = step4_deduplicate(df)
    df, rejected = step5_reject_bad_plans(df, plan_ids)
    df = step6_convert_numbers(df)
    df = step7_impute(df)
    df = step8_signup_dates(df)
    df = step9_billing_mismatch(df)
    clean = step10_finalise(df)

    counts = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(clean["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean["signup_date_invalid"].sum()),
    }
    return clean, rejected, counts

def clean_tickets(valid_ids):
    rows, _stats = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    unique, _removed = drop_duplicates_tickets(rows)
    tickets = pd.DataFrame(unique, columns=TICKET_COLUMNS)

    orphan = ~tickets["subscriber_id"].isin(valid_ids)
    rejected = [{"entity": "ticket", "record_id": tid, "reason": "orphan_subscriber"}
                for tid in tickets.loc[orphan, "ticket_id"]]
    tickets = tickets[~orphan].copy()

    # Parse to check every timestamp is valid, then write it back in its original ISO form.
    tickets["created_at"] = (pd.to_datetime(tickets["created_at"], format="%Y-%m-%dT%H:%M:%S")
                             .dt.strftime("%Y-%m-%dT%H:%M:%S"))
    tickets = tickets.sort_values("ticket_id").reset_index(drop=True)
    return tickets, rejected

def clean_usage(valid_ids, path=RAW_USAGE_PATH):
    usage = pd.read_csv(path, dtype=str, keep_default_na=False)
    orphan = ~usage["subscriber_id"].isin(valid_ids)
    rejected = [{"entity": "monthly_usage", "record_id": f"{sid}|{month}", "reason": "orphan_subscriber"}
                for sid, month in zip(usage.loc[orphan, "subscriber_id"], usage.loc[orphan, "month"])]
    usage = usage[~orphan].reset_index(drop=True)
    return usage, rejected    

def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run_clean():
    os.makedirs(CLEAN_DIR, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    raw = read_raw_subscribers()
    plan_ids = read_plan_ids()

    subscribers, rejected_subs, counts = clean_subscribers(raw, plan_ids)
    subscribers.to_csv(CLEAN_SUBSCRIBERS_PATH, index=False)

    valid_ids = set(subscribers["subscriber_id"])
    tickets, rejected_tickets = clean_tickets(valid_ids)
    tickets.to_csv(CLEAN_TICKETS_PATH, index=False)

    usage, rejected_usage = clean_usage(valid_ids)
    usage.to_csv(CLEAN_USAGE_PATH, index=False)

    rejected = pd.DataFrame(rejected_subs + rejected_tickets + rejected_usage, columns=REJECTED_COLUMNS)
    rejected.to_csv(REJECTED_PATH, index=False)

    counts.update({
        "subscribers_out": len(subscribers),
        "tickets_out": len(tickets) ,
        "usage_rows_out":  len(usage),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage) ,
    })
    return counts
    


def write_clean_log():
   counts = run_clean()
   sha256_run1 = sha256_of(CLEAN_SUBSCRIBERS_PATH)

   counts_run2 = run_clean()
   sha256_run2 = sha256_of(CLEAN_SUBSCRIBERS_PATH)

   if counts_run2 != counts:
        raise RuntimeError("the two cleaning runs produced different counts")

   log = {
        "exact_duplicates_dropped": counts["exact_duplicates_dropped"],
        "stale_key_duplicates_dropped": counts["stale_key_duplicates_dropped"],
        "rejected_subscribers": counts["rejected_subscribers"],
        "imputed_tenure_months": counts["imputed_tenure_months"],
        "imputed_monthly_charges_inr": counts["imputed_monthly_charges_inr"],
        "imputed_support_calls_30d": counts["imputed_support_calls_30d"],
        "billing_mismatch_flagged": counts["billing_mismatch_flagged"],
        "signup_date_invalid_flagged": counts["signup_date_invalid_flagged"],
        "subscribers_out": counts["subscribers_out"],
        "tickets_out": counts["tickets_out"],
        "usage_rows_out": counts["usage_rows_out"],
        "rejected_tickets": counts["rejected_tickets"],
        "rejected_usage_rows": counts["rejected_usage_rows"],
        "sha256_run1": sha256_run1,
        "sha256_run2": sha256_run2,
    }

   log = {k:(int(v) if isinstance(v,(int,np.integer)) else v) for k,v in log.items()}

   with open(CLEAN_LOG_PATH,'w',encoding='utf-8') as f :
       json.dump(log,f,indent=2)

   return log     



IMPUTATION_SEED = 7          # random.Random(7), as the brief requires
IMPUTATION_SAMPLE_SIZE = 200
def run_imputation_experiment(clean_path = CLEAN_SUBSCRIBERS_PATH, out_path = IMPUTATION_PATH) :

    clean =  pd.read_csv(clean_path,dtype={"subscriber_id": str, "plan_id": str})

    known = clean[~clean['monthly_charges_inr_imputed'].astype(bool)].sort_values('subscriber_id').reset_index(drop=True)
    n = len(known)

    rng = random.Random(IMPUTATION_SEED)
    hidden_idx = rng.sample(range(n),IMPUTATION_SAMPLE_SIZE)

    hidden = known.loc[hidden_idx]
    remaining = known.drop(index = hidden_idx)
     
    global_mean = remaining['monthly_charges_inr'].mean()
    global_median = remaining['monthly_charges_inr'].median()
    plan_medians = remaining.groupby('plan_id')['monthly_charges_inr'].median()

    predictions = {
        "global_mean" : pd.Series(global_mean,index=hidden.index),
        "global_median" : pd.Series(global_median,index = hidden.index),
        "plan_median" : hidden["plan_id"].map(plan_medians)
    } 
    
    true_charges = hidden["monthly_charges_inr"]

    rows =[{'strategy' : name , "mae_inr" : round(float((true_charges-pred).abs().mean()),2)}
           for name,pred in predictions.items()]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    result = pd.DataFrame(rows, columns=["strategy", "mae_inr"])
    result.to_csv(out_path,index=False)

    return result,n 








def main():
    raw = pd.read_csv('data/raw_subscribers.csv',dtype=str,keep_default_na=False)
    plans = pd.read_csv('data/plans.csv',dtype=str)

    valid_plans = set(plans['plan_id'])


    report = build_report(raw,valid_plans)

    audit_df = pd.DataFrame(list(report.items()),columns=["check", "value"])
    audit_df['value'] = audit_df['value'].astype(int)
    audit_df.to_csv("outputs/audit_report.csv",index=False)

    print(f"Wrote {AUDIT_PATH}")
    


    log = write_clean_log()

    print(f"Wrote {CLEAN_SUBSCRIBERS_PATH}, {CLEAN_TICKETS_PATH}, {CLEAN_USAGE_PATH}, "
          f"{REJECTED_PATH}, {CLEAN_LOG_PATH}")

    for key, value in log.items():
        print(f"  {key}: {value}")

    #task-6

    experiment , n_known = run_imputation_experiment()  

    print(f"Wrote {IMPUTATION_PATH} (200 hidden charges out of {n_known} known)")
    print(experiment.to_string(index=False))  


if __name__ == "__main__" :
    main()

    

