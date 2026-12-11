import os
from collections import Counter

import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

RAW_PATH = os.path.join("data", "raw_subscribers.csv")
CLEAN_PATH = os.path.join("data", "clean", "subscribers.csv")
REPORT_PATH = os.path.join("outputs", "validation_report.csv")

MISSING_TOKENS = {"", "NA", "null", "None"}

def safe_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def safe_float(value):
   
    try:
        return float(value)
    except (TypeError, ValueError):
        return None   

CONVERTERS = {"int": safe_int, "float": safe_float, "str": lambda v: v}    

def is_missing(value):
    return value is None or str(value).strip() in MISSING_TOKENS


def read_records(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).to_dict("records")

def validate_records(records , schema):
    errors=[]
    for field,rules in schema.items():
        value = records.get(field)
        if is_missing(value):
            if rules.get("required"):
                errors.append((field,"required"))
            continue  
        text = str(value)
        converted = CONVERTERS[rules['type']](text)
        if converted is None  :
            errors.append((field,"type")) 
            continue 

        if 'min' in rules and converted < rules['min']:
            errors.append((field,'min'))
        if 'max' in rules and converted > rules['max']:
            errors.append((field,'max'))
        if 'allowed' in rules and text not in rules['allowed']:
            errors.append((field,'allowed'))
    return errors                 


def validate_stage(stage,records,schema):

    counts = Counter()
    rows_with_any = 0
    for record in records:
        errors = validate_records(record,schema)
        counts.update(errors)
        if errors:
            rows_with_any += 1
    rows = [{
            'stage' : stage,
            'field' : field,
            'rule'  : rule,
            'violations' : n
        }  for (field,rule),n in sorted(counts.items()) ]

    rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation",
                 "violations": rows_with_any})

    return rows
 


def write_validation_report(raw_path = RAW_PATH, clean_path = CLEAN_PATH , out_path = REPORT_PATH, schema = SCHEMA):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rows = validate_stage("raw", read_records(raw_path), schema)
    if os.path.exists(clean_path):
        rows += validate_stage("clean", read_records(clean_path), schema)
    else:
        print(f"Note: {clean_path} does not exist yet; only the raw stage was validated. "
              "Run this script again after part_a_clean.py (Task 5).")
    report = pd.DataFrame(rows, columns=["stage", "field", "rule", "violations"])
    report.to_csv(out_path, index=False)
    return report

    

def main():
    report = write_validation_report()
    print(f"Wrote {REPORT_PATH}")
    print(report.to_string(index=False))

if __name__ == "__main__":
    main()

