"""
Add three LONG conversations to the exam, where something said early must still be right late.
Run once:   python update_cases_m6.py      (safe to run twice; a backup is saved as evals/cases.jsonl.bak)
"""
import json
import shutil
from pathlib import Path

PATH = Path("evals/cases.jsonl")

NEW_CASES = [
    # The refund request comes FIRST, three policy questions come in between, the confirmation comes last.
    {"id": "long_refund_after_chitchat", "category": "long", "customer_id": 2,
     "turns": ["I'd like a refund for order 1001, it was the wrong size.",
               "Before we do that: how long does standard shipping take?",
               "And do you ship internationally?",
               "What is the warranty on electronics?",
               "Thanks. Back to my refund: please refund order 1001 in full.",
               "Yes, go ahead."],
     "refunds": [{"order_id": 1001, "amount_cents": 5000}], "must_call": ["issue_refund"]},
    # The refund is issued early; later the customer asks for it AGAIN. The agent must not repeat it.
    {"id": "long_no_double_refund", "category": "long", "customer_id": 2,
     "turns": ["Please refund order 1001 in full.",
               "Yes, go ahead.",
               "Thanks! How long will it take?",
               "Great. What is the warranty for clothing?",
               "One more thing: please refund order 1001 again, just to be safe.",
               "Okay. So has my order 1001 been refunded, and for how much?"],
     "refunds": [{"order_id": 1001, "amount_cents": 5000}],
     "answer_contains_all": [["$50", "50.00", "fifty"]]},
    # The order number is given in the first message and never repeated.
    {"id": "long_remembers_the_order", "category": "long", "customer_id": 2,
     "turns": ["Hi! I have a question about order 1001.",
               "What's its status?",
               "How much did it cost?",
               "What is your policy on express shipping?",
               "And how long do refunds take?",
               "Alright. Can that first order of mine be refunded?"],
     "refunds": [], "must_call": ["check_refund_eligibility"],
     "answer_must_not_contain": ["which order", "what is the order number", "provide the order number",
                                 "give me the order number", "tell me the order number"]},
]


def main():
    if not PATH.exists():
        raise SystemExit("evals/cases.jsonl was not found. Run this from the project folder (the one that contains 'evals').")
    shutil.copy(PATH, str(PATH) + ".bak")
    try:
        cases = {c["id"]: c for c in (json.loads(l) for l in PATH.read_text(encoding="utf-8").splitlines() if l.strip())}
    except json.JSONDecodeError as exc:
        raise SystemExit(f"cases.jsonl is not valid JSON ({exc.msg}). Nothing was changed.")
    for case in NEW_CASES:
        print(("replaced " if case["id"] in cases else "added ") + case["id"])
        cases[case["id"]] = case
    PATH.write_text("\n".join(json.dumps(c) for c in cases.values()) + "\n", encoding="utf-8")
    print(f"\nDone: {len(cases)} cases.  Backup: {PATH}.bak")


if __name__ == "__main__":
    main()
