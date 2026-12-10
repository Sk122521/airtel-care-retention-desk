import numpy as np
import pandas as pd
import os

AUDIT_PATH = os.path.join("outputs","audit_report.csv")


def inspect(raw):
     raw_shape = raw.shape()
     contract_value_counts = raw['contract'].value_counts()
     city_value_counts = raw['city'].value_counts()
     return raw_shape,contract_value_counts,city_value_counts

def is_missing(col):
  cleaned = col.dropna().astype(str).str.strip().str.lower()

  return cleaned.isin(['na','null','none',''])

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

def main():
    raw = pd.read_csv('data/raw_subscribers.csv',dtype=str,keep_default_na=False)
    plans = pd.read_csv('data/plans.csv',dtype=str)

    valid_plans = set(plans['plan_id'])


    report = build_report(raw,valid_plans)

    audit_df = pd.DataFrame(list(report.items()),columns=["check", "value"])
    audit_df['value'] = audit_df['value'].astype(int)
    audit_df.to_csv("outputs/audit_report.csv",index=False)

    print(f"Wrote {AUDIT_PATH}")
    print(audit_df)


if __name__ == "__main__" :
    main()
