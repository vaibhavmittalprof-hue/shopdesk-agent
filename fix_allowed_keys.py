"""Teaches tests/test_eval_cases.py about the exam fields added since it was written.  Run once:  python fix_allowed_keys.py   (safe to repeat)"""
import re
from pathlib import Path

NEEDED = ["answer_max_words", "setup_sql"]
path = Path("tests/test_eval_cases.py")
if not path.exists():
    raise SystemExit("tests/test_eval_cases.py was not found. Run this from the project folder (the one that contains 'tests').")
text = path.read_text(encoding="utf-8")
match = re.search(r"(ALLOWED_KEYS\s*=\s*\{)(.*?)(\})", text, re.DOTALL)
if not match:
    raise SystemExit("Could not find the list of allowed fields. Open tests/test_eval_cases.py, find ALLOWED_KEYS and add "
                     + ", ".join(f'"{k}"' for k in NEEDED) + " to it by hand.")
missing = [key for key in NEEDED if f'"{key}"' not in match.group(2)]
if not missing:
    print("Already done: nothing to change.")
else:
    body = match.group(2).rstrip().rstrip(",") + ", " + ", ".join(f'"{key}"' for key in missing)
    path.write_text(text[:match.start()] + match.group(1) + body + match.group(3) + text[match.end():], encoding="utf-8")
    print("Done: added " + ", ".join(missing) + " to the allowed fields.")
