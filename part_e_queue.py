
import pandas as pd
import os
import json


EXTRACTION_RESULTS_PATH = os.path.join("outputs", "extraction_results.csv")
TICKETS_PATH = os.path.join("data", "clean", "tickets.csv")
CHURN_SCORES_PATH = os.path.join("outputs", "churn_scores.csv")
PRIORITY_QUEUE_PATH = os.path.join("outputs", "priority_queue.csv")
FEATURES_PATH = os.path.join("outputs", "subscriber_features.csv")
QUEUE_EVALUATION_PATH = os.path.join("outputs", "queue_evaluation.json")

QUEUE_LENGTH = 25
QUEUE_COLUMNS = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band",
                 "churn_probability"]
URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
RISK_RANK = {"High": 0, "Medium": 1, "Low": 2}
DECIMALS = 4

def load_candidates():
    results = pd.read_csv(EXTRACTION_RESULTS_PATH, dtype=str , keep_default_na=False)
    accepted = results[results["status"] == "accepted"][["ticket_id","issue_type","urgency"]]

    tickets = pd.read_csv(TICKETS_PATH,dtype=str, usecols=["ticket_id", "subscriber_id", "created_at"])
    scores = pd.read_csv(CHURN_SCORES_PATH, dtype={"subscriber_id": str})

    candidates = (accepted.merge(tickets, on= "ticket_id", how = "inner", validate = "one_to_one")
                         .merge(scores,on="subscriber_id",how="inner", validate = "many_to_one"))

    if len(candidates) != len(accepted):
        raise ValueError("every accepted ticket must have a subscriber and a churn score")
    
    candidates["urgency_rank"] = candidates["urgency"].map(URGENCY_RANK)
    candidates["risk_rank"] = candidates["risk_band"].map(RISK_RANK)
    if candidates[["urgency_rank", "risk_rank"]].isna().any().any():
        raise ValueError("unexpected urgency or risk_band value")
    return candidates

def build_queue(candidates ,key)   :
    return candidates.sort_values(key,kind="stable").head(QUEUE_LENGTH).reset_index(drop = True)

def queue_churn(queue, churned_by_subscriber):
    subscribers = queue["subscriber_id"].unique()
    return len(subscribers), float(churned_by_subscriber.loc[subscribers].mean())

def evaluate(urgency_only, risk_aware, features):
    churned = features.set_index("subscriber_id")["churned"]
    base_rate = float(churned.mean())
    urgency_n , urgency_rate = queue_churn(urgency_only, churned)
    risk_n , risk_rate = queue_churn(risk_aware, churned)

    return {
        "base_churn_rate" : round(base_rate, DECIMALS),
        "urgency_only_distinct_subscribers": urgency_n,
        "urgency_only_churn_rate": round(urgency_rate, DECIMALS),
         "risk_aware_distinct_subscribers": risk_n,
        "risk_aware_churn_rate": round(risk_rate, DECIMALS),
        "risk_aware_lift": round(risk_rate / base_rate, DECIMALS),
         "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()), 
         "risk_aware_high_band_tickets": int((risk_aware["risk_band"] == "High").sum()),   
    }



def main():
    candidates = load_candidates()
    urgency_only = build_queue(candidates,["urgency_rank","created_at","ticket_id"])
    risk_aware = build_queue(candidates,["urgency_rank","risk_rank","created_at","ticket_id"])

    os.makedirs("outputs", exist_ok=True)
    risk_aware[QUEUE_COLUMNS].to_csv(PRIORITY_QUEUE_PATH,index = False)

    print(f"Wrote {PRIORITY_QUEUE_PATH} (risk-aware queue, {len(risk_aware)} tickets "
          f"from {len(candidates)} accepted extractions)")

    print(risk_aware[QUEUE_COLUMNS].to_string(index=False))

    features = pd.read_csv(FEATURES_PATH, dtype={"subscriber_id": str},
                           usecols=["subscriber_id", "churned"])
    
    evaluation = evaluate(urgency_only,risk_aware,features)
    with open(QUEUE_EVALUATION_PATH,"w",encoding="utf-8") as f:
        json.dump(evaluation,f , indent=True)
    print(f"Wrote {QUEUE_EVALUATION_PATH}")
    for key, value in evaluation.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    main()