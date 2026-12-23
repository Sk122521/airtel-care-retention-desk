"""Part E1: validated ticket extraction with retry and feedback.

  * Task 2: extract(ticket_id, text, max_attempts) asks the language model for the
    contract's JSON, and when the reply cannot be parsed or breaks the contract, asks again with
    a feedback line that says what was wrong.
  * Task 3: measure it on the first 300 clean tickets with max_attempts 1, 2 and 3
            -> outputs/extraction_tradeoff.csv, outputs/extraction_results.csv,
               outputs/prompt_cleaning.json, outputs/extraction_quality.json

The model is the offline stand-in mock_llm.mock_extract: no key, no network. It makes a
first-attempt mistake on some tickets and repairs it only if the retry prompt contains the word
"invalid"; one ticket in forty-one never answers in JSON at all.

Run from the repository root:  python part_e_extract.py
"""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

TICKETS_PATH = os.path.join("data", "clean", "tickets.csv")
TRADEOFF_PATH = os.path.join("outputs", "extraction_tradeoff.csv")
RESULTS_PATH = os.path.join("outputs", "extraction_results.csv")
CLEANING_PATH = os.path.join("outputs", "prompt_cleaning.json")
QUALITY_PATH = os.path.join("outputs", "extraction_quality.json")

SAMPLE_SIZE = 300                 # the first 300 rows of data/clean/tickets.csv, in ticket_id order
ATTEMPT_SETTINGS = [1, 2, 3]      # max_attempts values to compare
RESULTS_MAX_ATTEMPTS = 2          # extraction_results.csv and the quality check use this run
DECIMALS = 4

# A ticket's own category, mapped onto the contract's issue_type values (for the quality check).
CATEGORY_TO_ISSUE_TYPE = {"billing": "billing", "router": "technical", "roaming": "technical",
                          "sim": "technical", "cancellation": "cancellation", "other": "other"}
FEEDBACK_PREFIX = "Your previous response was invalid:"


# ================================================================ Task 2: retry with feedback

def parse_feedback(error):
    """Feedback after a reply that was not a single JSON object (prose, a code fence, ...)."""
    return (f"{FEEDBACK_PREFIX} it was not a single JSON object ({error}). "
            "Reply with the JSON object only, without a code fence or any other text.")


def validation_feedback(problems):
    """Feedback after a reply that parsed but broke the contract."""
    return f"{FEEDBACK_PREFIX} " + "; ".join(problems) + "."


def extract(ticket_id, text, max_attempts):
    """Ask the model for the contract's JSON for one ticket, with up to max_attempts calls.

    Attempt 1 uses build_prompt(text). After a failed attempt the next prompt is
    build_prompt(text, feedback), where feedback starts with 'Your previous response was invalid:'
    and says what was wrong. build_prompt places the feedback BEFORE the 'MESSAGE: <text>' line,
    which stays the last line (the model reads everything after the last 'MESSAGE:' as the
    customer's text). Nothing is ever repaired by code: only a reply that parses AND passes
    check() is accepted.

    Returns a dict:
      status          'accepted' or 'rejected'
      attempts        the attempt that succeeded, or max_attempts for a rejected ticket
      failure_reason  '' when accepted, else the LAST failure: 'parse' or 'validation'
      result          the accepted JSON object, or None
      calls           model calls made (a rejected ticket makes max_attempts calls)
      prompt_chars    total length of every prompt sent, retries included
    """
    feedback = ""
    calls = 0
    prompt_chars = 0
    failure_reason = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        calls += 1
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw)
        except ValueError as error:
            failure_reason = "parse"
            feedback = parse_feedback(error)
            continue

        problems = check(result)
        if problems:
            failure_reason = "validation"
            feedback = validation_feedback(problems)
            continue

        return {"status": "accepted", "attempts": attempt, "failure_reason": "",
                "result": result, "calls": calls, "prompt_chars": prompt_chars}

    return {"status": "rejected", "attempts": max_attempts, "failure_reason": failure_reason,
            "result": None, "calls": calls, "prompt_chars": prompt_chars}


def load_sample(n=300, path=TICKETS_PATH):
    """The first n rows of data/clean/tickets.csv in ticket_id order, texts cleaned for the prompt."""
    tickets = pd.read_csv(path).sort_values("ticket_id").head(n).reset_index(drop=True)
    tickets["prompt_text"] = tickets["text"].map(clean_for_prompt)
    return tickets


# ================================================================ Task 3: measure

def run_extraction(sample, max_attempts):
    """extract() on every ticket of the sample; one outcome dict per ticket, in ticket_id order."""
    outcomes = []
    for ticket_id, text in zip(sample["ticket_id"], sample["prompt_text"]):
        outcome = extract(ticket_id, text, max_attempts)
        outcome["ticket_id"] = ticket_id
        outcomes.append(outcome)
    return outcomes


def tradeoff_row(outcomes, max_attempts):
    """accepted, rejected, mean_attempts and prompt_chars for one max_attempts setting.
    mean_attempts = total model calls / number of tickets; a rejected ticket counts all of its
    max_attempts calls (this is not an average over the accepted tickets only).
    prompt_chars = the total length of every prompt sent, retries included."""
    accepted = sum(o["status"] == "accepted" for o in outcomes)
    return {
        "max_attempts": max_attempts,
        "accepted": accepted,
        "rejected": len(outcomes) - accepted,
        "mean_attempts": round(sum(o["calls"] for o in outcomes) / len(outcomes), DECIMALS),
        "prompt_chars": sum(o["prompt_chars"] for o in outcomes),
    }


def results_table(outcomes):
    """One row per ticket: issue_type and urgency stay empty for rejected tickets, and
    failure_reason stays empty for accepted ones."""
    rows = []
    for o in outcomes:
        found = o["result"] or {}
        rows.append({
            "ticket_id": o["ticket_id"],
            "status": o["status"],
            "attempts": o["attempts"],
            "failure_reason": o["failure_reason"],
            "issue_type": found.get("issue_type", ""),
            "urgency": found.get("urgency", ""),
        })
    return pd.DataFrame(rows, columns=["ticket_id", "status", "attempts", "failure_reason",
                                       "issue_type", "urgency"])


def prompt_cleaning(sample):
    """Characters of the 300 raw ticket texts against the same texts after clean_for_prompt."""
    before = int(sample["text"].str.len().sum())
    after = int(sample["prompt_text"].str.len().sum())
    return {"chars_before": before, "chars_after": after,
            "reduction_pct": round(100 * (before - after) / before, 2)}


def extraction_quality(sample, outcomes):
    """Share of ACCEPTED tickets whose extracted issue_type equals the ticket's own category,
    mapped billing->billing, router/roaming/sim->technical, cancellation->cancellation,
    other->other."""
    category = dict(zip(sample["ticket_id"], sample["category"]))
    accepted = [o for o in outcomes if o["status"] == "accepted"]
    agree = sum(o["result"]["issue_type"] == CATEGORY_TO_ISSUE_TYPE[category[o["ticket_id"]]]
                for o in accepted)
    return {"accepted": len(accepted),
            "issue_type_agreement": round(agree / len(accepted), DECIMALS) if accepted else 0.0}


def write_csv(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def write_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ================================================================ run

def main():
    sample = load_sample(SAMPLE_SIZE)

    # Task 3: the same 300 tickets with max_attempts 1, 2 and 3
    runs = {m: run_extraction(sample, m) for m in ATTEMPT_SETTINGS}

    tradeoff = pd.DataFrame([tradeoff_row(runs[m], m) for m in ATTEMPT_SETTINGS],
                            columns=["max_attempts", "accepted", "rejected", "mean_attempts",
                                     "prompt_chars"])
    write_csv(tradeoff, TRADEOFF_PATH)
    print(f"Wrote {TRADEOFF_PATH}")
    print(tradeoff.to_string(index=False))

    chosen_run = runs[RESULTS_MAX_ATTEMPTS]
    results = results_table(chosen_run)
    write_csv(results, RESULTS_PATH)
    print(f"Wrote {RESULTS_PATH} (max_attempts={RESULTS_MAX_ATTEMPTS}): "
          f"{(results['status'] == 'accepted').sum()} accepted, "
          f"{(results['status'] == 'rejected').sum()} rejected")

    cleaning = prompt_cleaning(sample)
    write_json(cleaning, CLEANING_PATH)
    print(f"Wrote {CLEANING_PATH}: {cleaning}")

    quality = extraction_quality(sample, chosen_run)
    write_json(quality, QUALITY_PATH)
    print(f"Wrote {QUALITY_PATH}: {quality}")


if __name__ == "__main__":
    main()       