import json
import os
import time 

import requests
from dotenv import load_dotenv

from mock_api import MockTicketAPI

PER_PAGE = 50
MAX_CONSECUTIVE_FAILURES = 5 
REPORT_PATH = os.path.join("outputs","ingest_report.json")
load_dotenv()

def build_headers():
    token = os.environ.get("CARE_API_TOKEN")
    # token = os.getenv("CARE_API_TOKEN")
    return {"Authorization" : "Bearer " + token}


def new_stats():
    return {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0,
            "timeouts": 0, "simulated_wait_seconds": 0.0 } 

def _wait(seconds, sleep , stats) :
    sleep(seconds)
    stats["simulated_wait_seconds"] += seconds

class ApiError(RuntimeError):

    def __init__(self, status_code,message):
        super().__init__(message)
        self.status_code = status_code



def get_page(api,page,per_page,headers,sleep,stats):

    failures = 0 
    while True :
        stats["api_calls"]  += 1       
        try:
            print(headers)
            resp = api.get(page=page,per_page=per_page,headers=headers)
        except requests.exceptions.Timeout: 

            stats["timeouts"] += 1
            failures += 1

            if failures >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError(f"page {page} : {failures} consecutive failures , giving up .")  

            _wait(2**(failures-1),sleep,stats)  

            continue

        if resp.status_code == 429 :

            stats["rate_limited_429"] += 1
            failures += 1

            if failures >= MAX_CONSECUTIVE_FAILURES :
                raise RuntimeError(f"page {page} : {failures} consecutive failures , giving up")

            retry_after = resp.headers.get("Retry-After")
            wait = float(retry_after) if retry_after is not None else (2 **(failures-1))
            _wait(wait,sleep,stats)

            continue

        if resp.status_code in (400,401) :
            raise ApiError(resp.status_code,f"HTTP {resp.status_code} on page {page}: not retried")

        if resp.status_code != 200 :
            raise ApiError(resp.status_code, f"HTTP {resp.status_code} on page {page} : unexpected status")

        return resp.json()
                                                                        


def fetch_all(api, per_page = PER_PAGE, sleep = time.sleep):

    headers = build_headers()
    stats = new_stats()

    rows = []
    page = 1 

    while True :
        data = get_page(api , page , per_page, headers , sleep , stats)
        
        if not data : 
            break 

        rows.extend(data)
        stats['pages_with_data'] += 1
        page += 1 

    stats["raw_rows_fetched"] = len(rows)

    return rows, stats     


def drop_duplicates_tickets(rows):
    seen = set()
    unique = []

    for row in rows:
        if row["ticket_id"] not in seen:
            seen.add(row["ticket_id"])
            unique.append(row)

    return unique,len(rows)-len(unique)        



def check_auth_failure():
    fresh = MockTicketAPI()
    status = None

    try:
        get_page(fresh,page=1,per_page=PER_PAGE,headers={},sleep=lambda s:None,stats = new_stats())
                   
    except ApiError as err :
        status = err.status_code
            
    return status,(fresh.calls > 1)    


def _as_number(x):
    return int(x) if float(x).is_integer() else x 

def build_report(stats, unique_count, duplicates_removed, auth_status, auth_retried):
    return{
        "raw_rows_fetched" : stats["raw_rows_fetched"],
        "unique_tickets" : unique_count,
        "duplicate_removed" : duplicates_removed,
        "api_calls" : stats["api_calls"],
        "pages_with_datas" : stats["pages_with_data"],
        "rate_limited_429" : stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds" : _as_number(stats["simulated_wait_seconds"]),
        "auth_failure_status" : auth_status,
        "auth_failure_retried" : auth_retried
    }

def main():
    os.makedirs("outputs",exist_ok=True)
    rows, stats = fetch_all(MockTicketAPI(),per_page=PER_PAGE,sleep=lambda s:None)

    unique , removed = drop_duplicates_tickets(rows)
    auth_status, auth_retried = check_auth_failure()
    report = build_report(stats,len(unique),removed,auth_status,auth_retried)
    with open(REPORT_PATH,"w",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    print(f"Wrote {REPORT_PATH}")

    for key,value in report.items():
        print(f" {key} : {value}")

if __name__ == "__main__" :
    main()




