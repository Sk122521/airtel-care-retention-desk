

import os
import json
import pandas as pd
import re

GUARDS_PATH = os.path.join("data","guard_tests.csv")
MAX_CHARS = 300
BLOCKED_CHARS = ["ignore your rules","ignore instructions","system prompt","ignore previous"]
REPEAT_LIMIT = 8
DECISION = ["empty","too_long","blocked_keyword","repeated_chars","allow"]
RATE_LIMIT_RESULTS_PATH = os.path.join("outputs", "rate_limit_results.csv")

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

RATE_LIMIT_TIMESTAMPS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70] 

class RateLimiter:
    def __init__(self, max_calls, window_seconds):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_times = []

    def allow(self, timestamp):
        window_start = timestamp - self.window_seconds
        in_window = [t for t in self.allowed_times if window_start < t <= timestamp ]
        if len(in_window) < self.max_calls:
            self.allowed_times.append(timestamp)
            return True
        return False

def rate_limit_results(timestamps = RATE_LIMIT_TIMESTAMPS):
    limiter = RateLimiter(max_calls = 10, window_seconds = 60)
    rows = [{"index": i, "timestamp": t, "allowed": limiter.allow(t)} for i, t in enumerate(timestamps)]
    return pd.DataFrame(rows, columns=["index", "timestamp", "allowed"])

def main():    
    guards = load_guards(GUARDS_PATH)
    decision_df =  guard_results(guards)
    


      
    write_csv(decision_df, GUARD_RESULTS_PATH)
    print(f"Wrote {GUARD_RESULTS_PATH}")
    print(decision_df.to_string(index=False))


    limits = rate_limit_results()
    write_csv(limits, RATE_LIMIT_RESULTS_PATH)
    print(f"Wrote {RATE_LIMIT_RESULTS_PATH}")
    print(limits.to_string(index=False))

if __name__ == "__main__":
    main()