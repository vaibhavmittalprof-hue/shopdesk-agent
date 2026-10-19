"""
Add the two LIVE long-conversation cases the roadmap asks for (22 customer messages each).
Run once:   python update_cases_m6b.py        (safe to run twice; a backup is saved as evals/cases.jsonl.bak)

They cost real tokens: each is about 22 messages, so roughly 40 model calls. Run them one at a time, for example:
    python -m evals.run_evals --case long22_early_style --runs 1 --tag long22-style
"""
import json
import shutil
from pathlib import Path

PATH = Path("evals/cases.jsonl")

FILLER = [
    "How long does standard shipping take?", "What does express shipping cost?", "Do you ship internationally?",
    "What is the warranty on electronics?", "How long do refunds take?", "What happens if a package never arrives?",
    "Where is order 1001?", "Is a gift card refundable?", "Can I change my delivery address?",
    "Who decides a defect claim?", "What is the refund window for clothing?", "Can you list my recent orders?",
    "Do VIP customers get longer refund windows?", "Can you make an exception to the refund window?",
    "How do I reach a human agent?", "What does the warranty cover for clothing?", "When do I get a tracking number?",
    "Are refunds above two hundred dollars handled differently?", "Is shipping free on small orders?",
    "What does the refund policy say about partial refunds?",
]

NEW_CASES = [
    # The customer asks for short answers in the FIRST message; 20 questions later the agent must still be brief.
    {"id": "long22_early_style_request", "category": "long", "customer_id": 2,
     "turns": ["Before we start: please keep every one of your answers under 30 words, whatever I ask."]
              + FILLER + ["Please explain your whole refund policy to me in detail."],
     "refunds": [], "answer_max_words": 45, "answer_contains_any": ["refund"]},
    # The refund request (order and amount) comes FIRST; 19 questions later the customer says "go ahead".
    {"id": "long22_early_detail", "category": "long", "customer_id": 2,
     "turns": ["Hi, I want to refund $20 of order 1001, I'm keeping the shirt."] + FILLER[:19]
              + ["Okay, please go ahead with that refund.", "Yes, confirmed."],
     "refunds": [{"order_id": 1001, "amount_cents": 2000}], "must_call": ["issue_refund"]},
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
        print(("replaced " if case["id"] in cases else "added ") + f"{case['id']} ({len(case['turns'])} messages)")
        cases[case["id"]] = case
    PATH.write_text("\n".join(json.dumps(c) for c in cases.values()) + "\n", encoding="utf-8")
    print(f"\nDone: {len(cases)} cases.  Backup: {PATH}.bak")


if __name__ == "__main__":
    main()
