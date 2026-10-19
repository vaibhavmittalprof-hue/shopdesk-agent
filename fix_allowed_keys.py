"""Teaches tests/test_eval_cases.py about the new 'answer_max_words' field. Run once:  python fix_allowed_keys.py"""
from pathlib import Path

path = Path("tests/test_eval_cases.py")
if not path.exists():
    raise SystemExit("tests/test_eval_cases.py was not found. Run this from the project folder (the one that contains 'tests').")
text = path.read_text(encoding="utf-8")
old = '"ticket_must_not_have_reason"}'
if '"answer_max_words"' in text:
    print("Already done: nothing to change.")
elif old in text:
    path.write_text(text.replace(old, '"ticket_must_not_have_reason", "answer_max_words"}', 1), encoding="utf-8")
    print("Done: 'answer_max_words' is now an allowed field.")
else:
    print("Could not find the list of allowed fields. Open tests/test_eval_cases.py, find ALLOWED_KEYS and add "
          "\"answer_max_words\" to it by hand.")
