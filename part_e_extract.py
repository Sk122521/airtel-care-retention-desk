

import os
import pandas as pd
from mock_llm import mock_extract
from contract import build_prompt,check,clean_for_prompt,parse
TICKETS_PATH = os.path.join("data", "clean", "tickets.csv")
FEEDBACK_PREFIX = "Your previous response was invalid:"


def parse_feedback(error):
    """Feedback after a reply that was not a single JSON object (prose, a code fence, ...)."""
    return (f"{FEEDBACK_PREFIX} it was not a single JSON object ({error}). "
            "Reply with the JSON object only, without a code fence or any other text.")


def validation_feedback(problems):
    """Feedback after a reply that parsed but broke the contract."""
    return f"{FEEDBACK_PREFIX} " + "; ".join(problems) + "."

def extract(ticketid,text,max_attempts):
    feedback = ""
    calls = 0
    prompt_chars = 0
    failure_reason = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text,feedback)
        calls += 1
        prompt_chars += len(prompt)
        raw = mock_extract(prompt,ticketid,attempt)
        try:
           result =  parse(raw)
        except ValueError as error:
            failure_reason = "parse"
            feedback = parse_feedback(error)
            continue
        problems = check(result)
        if problems:
            failure_reason = "validation"
            feedback = validation_feedback(problems)
            continue
        return {
            "status":"accepted",
            "attempts": attempt,
            "failure_reason" : "",
            "result" : result,
            "calls" : calls,
            "prompt_chars":prompt_chars
        }
    return {
         "status":"rejected",
                    "attempts": max_attempts,
                    "failure_reason" : failure_reason,
                    "result" : None,
                    "calls" : calls,
                    "prompt_chars":prompt_chars
    }


def load_sample(n=300, path=TICKETS_PATH):
    tickets = pd.read_csv(path).sort_values("ticket_id").head(n).reset_index(drop=True)
    tickets['prompt_text'] = tickets["text"].map(clean_for_prompt)
    return tickets

def main():
    sample = load_sample(10)
    for ticket_id, text in zip(sample["ticket_id"], sample["prompt_text"]):
        outcome = extract(ticket_id, text, max_attempts=2)
        found = outcome["result"] or {}
        print(f"{ticket_id}: {outcome['status']:8s} attempts={outcome['attempts']} "
              f"reason={outcome['failure_reason'] or '-':10s} "
              f"issue_type={found.get('issue_type', '-')} urgency={found.get('urgency', '-')}")


if __name__ == "__main__":
    main()        