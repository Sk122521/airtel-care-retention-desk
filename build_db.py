import os 

import sqlite3

import pandas as pd

DB_PATH = os.path.join("data", "care.db")
SCHEMA_PATH = "schema.sql"
COUNTS_PATH = os.path.join("outputs", "db_counts.csv")
CONSTRAINT_TESTS_PATH = os.path.join("outputs", "constraint_tests.csv")

PLANS_PATH = os.path.join("data", "plans.csv")
AGENTS_PATH = os.path.join("data", "agents.csv")
CLEAN_SUBSCRIBERS_PATH = os.path.join("data", "clean", "subscribers.csv")
CLEAN_TICKETS_PATH = os.path.join("data", "clean", "tickets.csv")
CLEAN_USAGE_PATH = os.path.join("data", "clean", "monthly_usage.csv")

TABLE_ORDER = ["plans", "agents", "subscribers", "tickets", "monthly_usage"]

COUNT_ORDER = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]

TABLE_ORDER = ["plans", "agents", "subscribers", "tickets", "monthly_usage"]

COUNT_ORDER = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]

PLAN_COLUMNS = ["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"]
AGENT_COLUMNS = ["agent_id", "agent_name", "city", "hours_before", "hours_after"]
# The bookkeeping columns (*_imputed, billing_mismatch, signup_date_invalid) stay out of the
# database; country and the default of support_calls_30d come from the schema.
SUBSCRIBER_COLUMNS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract",
                      "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
                      "signup_date", "cancellation_reason", "retention_offer_declined", "churned"]
TICKET_COLUMNS = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority",
                  "city", "agent_id", "resolution_hours", "text"]
USAGE_COLUMNS = ["subscriber_id", "month", "data_gb"]

def _text(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

def _none_if_empty(value):
    return None if value == "" else value

def load_plans():
    df = _text(PLANS_PATH)
    return [(r.plan_id, r.plan_name, r.line, int(r.monthly_price_inr), int(r.data_cap_gb)) for r in df.itertuples(index = False)]

def load_agents():
    df = _text(AGENTS_PATH)
    return [(r.agent_id, r.agent_name, r.city, float(r.hours_before), float(r.hours_after))
            for r in df.itertuples(index=False)]

def load_subscribers():
    df = _text(CLEAN_SUBSCRIBERS_PATH)
    rows = []
    for r in df.itertuples(index=False):
        rows.append((
            r.subscriber_id, r.name, r.phone, r.city, r.plan_id, r.contract,
            int(r.tenure_months), float(r.monthly_charges_inr), int(r.support_calls_30d),
            1 if r.autopay == "Yes" else 0,                    # autopay stored as 1 / 0
            _none_if_empty(r.signup_date),                     # 18 unreadable dates -> NULL
            _none_if_empty(r.cancellation_reason),             # did not cancel -> NULL
            int(r.retention_offer_declined), int(r.churned),
        ))
    return rows

def load_tickets():
    df = _text(CLEAN_TICKETS_PATH)
    rows = []
    for r in df.itertuples(index=False):
        hours = None if r.resolution_hours == "" else float(r.resolution_hours)   # open -> NULL
        rows.append((r.ticket_id, r.subscriber_id, r.created_at, r.category, r.channel,
                     r.priority, r.city, r.agent_id, hours, r.text))
    return rows


def load_usage():
    df = _text(CLEAN_USAGE_PATH)
    return [(r.subscriber_id, r.month, float(r.data_gb)) for r in df.itertuples(index=False)]

LOADERS = {
    "plans": (PLAN_COLUMNS, load_plans),
    "agents": (AGENT_COLUMNS, load_agents),
    "subscribers": (SUBSCRIBER_COLUMNS, load_subscribers),
    "tickets": (TICKET_COLUMNS, load_tickets),
    "monthly_usage": (USAGE_COLUMNS, load_usage),
}

def connect(db_path = DB_PATH):
   con = sqlite3.connect(db_path)
   con.execute("PRAGMA foreign_keys = ON")
   return con

def _text(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

def insert_rows(con,table,columns,rows):
    placeholder = ", ".join("?" for _ in columns)
    sql = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholder})"
    con.executemany(sql,rows)

def load_all(con):
    for table in TABLE_ORDER:
       columns,loader = LOADERS[table]
       insert_rows(con,table,columns,loader())
    con.commit()   



def create_schema(con,schema_path = SCHEMA_PATH):
    with open(schema_path,encoding='utf-8') as f :
       con.executescript(f.read())

def table_counts(con):
    return {table : con.execute(f"SELECT COUNT(*) FROM {table} ").fetchone()[0] for table in COUNT_ORDER}    

def write_counts(counts,path=COUNTS_PATH):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    (pd.DataFrame(list(counts.items()),columns=["table","rows"])).to_csv(path,index=False)


def build_database(db_path = DB_PATH):
    if os.path.exists(db_path):
        os.remove(db_path)

    con = connect(db_path)
    try:
        create_schema(con)
        load_all(con)
        return table_counts(con)
    finally:
        con.close()

TEST_SUBSCRIBER_ID = "S9001"      # not in the data (ids run S0001 ... S2400)
TEST_PHONE = "8000000001"         # not in the data (every generated phone starts with 9)
TEST_TICKET_ID = "T9999"  # not in the data (3,582 tickets at most)


def valid_test_subscriber():
    """A complete, valid subscriber that does not exist yet (country left to its default)."""
    return {
        "subscriber_id": TEST_SUBSCRIBER_ID, "name": "Test Subscriber", "phone": TEST_PHONE,
        "city": "Pune", "plan_id": "P01", "contract": "one-year", "tenure_months": 12,
        "monthly_charges_inr": 299.0, "support_calls_30d": 0, "autopay": 1,
        "signup_date": "2025-10-31", "cancellation_reason": None,
        "retention_offer_declined": 0, "churned": 0,
    }

def valid_test_ticket(con):
    """A complete ticket for an existing subscriber and an existing agent."""
    subscriber_id = con.execute("SELECT subscriber_id FROM subscribers ORDER BY subscriber_id LIMIT 1").fetchone()[0]
    agent_id = con.execute("SELECT agent_id FROM agents ORDER BY agent_id LIMIT 1").fetchone()[0]
    return {
        "ticket_id": TEST_TICKET_ID, "subscriber_id": subscriber_id,
        "created_at": "2026-10-31T10:00:00", "category": "billing", "channel": "app",
        "priority": "Low", "city": "Pune", "agent_id": agent_id, "resolution_hours": None,
        "text": "Test ticket.",
    }

def insert_dict(con,table,row):
    columns = list(row)
    placeholders = ", ".join("?" for _ in columns)
    con.execute(f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})",
                [row[c] for c in columns])

def except_integrity_error(con,test_name,table,row):
     try:
         insert_dict(con,table,row)
         result = {"test": test_name, "raised": False, "message": "no error raised"}
     except sqlite3.IntegrityError as err:
         result = {"test": test_name, "raised": True, "message": str(err)}
     finally:
        con.rollback()
     return result

def default_test(con):
    row = valid_test_subscriber()
    del row['support_calls_30d']
    try:
        insert_dict(con,"subscribers",row)
        country, calls = con.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = ?",
            (TEST_SUBSCRIBER_ID,)).fetchone()
        result = {"test": "defaults", "raised": False,
                  "message": f"country={country};support_calls_30d={calls}"}
    except sqlite3.IntegrityError as err:
        result = {"test": "defaults", "raised": True, "message": str(err)}
    finally:
        con.rollback()

    return result        
        


def run_constraint_test(db_path = DB_PATH):
    con = connect(db_path)
    try:
        existing_phone = con.execute( "SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]
        results = [
            except_integrity_error(con,"fk_unknown_plan", "subscribers",{**valid_test_subscriber(), "plan_id": "P99"}),
             except_integrity_error(con, "pk_duplicate", "subscribers",{**valid_test_subscriber(), "subscriber_id": "S0001"}),
              except_integrity_error(con,"unique_phone", "subscribers",{**valid_test_subscriber(), "phone": existing_phone}),
               except_integrity_error(con,"not_null_name", "subscribers",{**valid_test_subscriber(), "name": None}),
                except_integrity_error(con,"fk_unknown_subscriber", "tickets",{**valid_test_ticket(con), "subscriber_id": "S9999"}),
                default_test(con)

        ]
        return results
   
    finally:     
       con.close()


def write_constraint_tests(results,path=CONSTRAINT_TESTS_PATH):
    os.makedirs(os.path.dirname(path),exist_ok = True)
    pd.DataFrame(results,columns=['test','raised','message']).to_csv(path,index=False)

def main():
    counts = build_database()
    write_counts(counts)

    for (table,n) in counts.items():
        print(f" {table}: {n}")
#task-2
    results = run_constraint_test()    
    write_constraint_tests(results)
    con = connect()
    try:
        counts_after = table_counts(con)
    finally:
        con.close()
    if counts_after != counts:
        raise RuntimeError(f"constraint tests changed the data: {counts} -> {counts_after}")
    print(f"Wrote {CONSTRAINT_TESTS_PATH} (table counts unchanged after the tests)")
    for r in results:
        print(f"  {r['test']}: raised={r['raised']} | {r['message']}")

if __name__ == "__main__":
    main()
