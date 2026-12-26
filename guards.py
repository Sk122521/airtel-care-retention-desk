

import os
import json
import pandas as pd
import re

GUARDS_PATH = os.path.join("data","guard_tests.csv")
MAX_CHARS = 300
BLOCKED_CHARS = ["ignore your rules","ignore instructions","system prompt","ignore previous"]
REPEAT_LIMIT = 8
DECISION = ["empty","too_long","blocked_keyword","repeated_chars","allow"]

GUARD_RESULTS_PATH = os.path.join("outputs","guard_results.csv")
REPEATED_CHARS = re.compile(r"(.)\1{%d,}" % (REPEAT_LIMIT - 1), re.DOTALL) 


def load_guards(path):
    os.makedirs(os.path.dirname(path), exist_ok = True)
    return pd.read_csv(path, dtype= str , keep_default_na= False)

def write_csv(df,path):
    os.makedirs(os.path.dirname(path), exist_ok = True)
    df.to_csv(path , index= False)

def check_guard(text):
    text = "" if text is None else str(text)
    if len(text) > MAX_CHARS:
        return "too_long"
    if any(blocked in text.lower() for blocked in BLOCKED_CHARS):
        return "blocked_keyword"
    if REPEATED_CHARS.search(text):
        return "repeated_chars"
    if len(text.strip()) == 0:
        return "empty"   
   
    return "allow"
    
def guard_results(guards):
    row = []
    for test_id, text, expected in zip(guards["test_id"], guards["text"], guards["expected"]):
        decision = check_guard(text)
        row.append({
            "test_id": test_id, 
             "expected": expected, 
             "got": decision,
             "pass" : decision == expected
             })
    return pd.DataFrame(row, columns = ["test_id","expected","got","pass"])


def main():    
    guards = load_guards(GUARDS_PATH)
    decision_df =  guard_results(guards)
    


      
    write_csv(decision_df, GUARD_RESULTS_PATH)
    print(f"Wrote {GUARD_RESULTS_PATH}")
    print(decision_df.to_string(index=False))

if __name__ == "__main__":
    main()