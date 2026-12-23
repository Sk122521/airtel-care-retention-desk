"""Part E1, Task 1: one contract, two uses.

The JSON contract a ticket extraction must follow is defined ONCE, in the dictionary CONTRACT.
That single definition is used twice:
  * build_prompt() serialises it into the prompt, so the model is told the rules;
  * check() reads it to validate the model's reply, so the rules can never drift apart.
There is no second copy of the allowed values anywhere in the project.

parse() is strict: it accepts only a reply that is exactly one JSON object. It never repairs a
reply; a reply wrapped in a markdown code fence is a parse failure.
"""
import json

# The single definition of the contract. Each key maps to its rule:
#   type     string | string_or_null | enum | boolean | number_or_null
#   allowed  the permitted values of an enum
#   note     extra guidance that is shown to the model in the prompt
CONTRACT = {
    "reasoning": {"type": "string", "note": "one sentence"},
    "customer_name": {"type": "string_or_null"},
    "product": {"type": "string_or_null"},
    "issue_type": {"type": "enum", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "enum", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number_or_null", "note": "a boolean is not a number"},
}

INSTRUCTION = "Write only valid JSON following this contract"
MESSAGE_PREFIX = "MESSAGE: "


def clean_for_prompt(text):
    """Remove every "!" and collapse all runs of whitespace into single spaces."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """The instruction, the contract serialised from CONTRACT, the feedback (if any), and LAST the
    line 'MESSAGE: <text>'. The feedback must come before the MESSAGE line: the model reads
    everything after the last 'MESSAGE:' as the customer's text."""
    lines = [INSTRUCTION, json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)
    lines.append(MESSAGE_PREFIX + text)
    return "\n".join(lines)


def parse(raw):
    """Strict json.loads. Raises ValueError for anything that is not exactly one JSON object:
    invalid JSON, a code-fenced reply, prose, or valid JSON that is not an object (a list, a
    number, a string). json.JSONDecodeError is itself a subclass of ValueError."""
    if not isinstance(raw, str):
        raise ValueError("reply is not text")
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError("reply is not a JSON object")
    return result


def _is_number(value):
    # bool is a subclass of int in Python, so True / False must be excluded explicitly.
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _type_ok(value, rule):
    kind = rule["type"]
    if kind == "string":
        return isinstance(value, str)
    if kind == "string_or_null":
        return value is None or isinstance(value, str)
    if kind == "enum":
        return value in rule["allowed"]
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number_or_null":
        return value is None or _is_number(value)
    raise ValueError(f"unknown rule type {kind!r} in CONTRACT")


def _describe(rule):
    """A short description of a rule, built from CONTRACT, for problem messages."""
    kind = rule["type"]
    if kind == "enum":
        return "one of " + ", ".join(rule["allowed"])
    return {"string": "a string", "string_or_null": "a string or null", "boolean": "true or false",
            "number_or_null": "a number or null (not a boolean)"}[kind]


def check(result):
    """Return the list of problems with a parsed reply (empty when it follows the contract):
    missing keys, unexpected keys, wrong types and values outside the allowed lists."""
    if not isinstance(result, dict):
        return ["reply is not a JSON object"]
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key '{key}'")
        elif not _type_ok(result[key], rule):
            problems.append(f"'{key}' must be {_describe(rule)}, got {json.dumps(result[key])}")
    for key in result:
        if key not in CONTRACT:
            problems.append(f"unexpected key '{key}'")
    return problems