"""
Teaches tests/test_eval_cases.py about the exam fields added since it was written.  Run once:  python fix_allowed_keys.py   (safe to repeat)
  * new fields:  answer_max_words, setup_sql, customer_wants, staff, only_impl
  * one rule loosened, precisely: an expected refund above the $200 limit is allowed when the case says staff approve it
"""
import re
from pathlib import Path

NEEDED = ["answer_max_words", "setup_sql", "customer_wants", "staff", "only_impl", "first_route"]
OLD_RULE = ('assert total <= APPROVAL_LIMIT_CENTS, f"{case[\'id\']}: needs approval, so it cannot be an expected refund"')
NEW_RULE = ('assert total <= APPROVAL_LIMIT_CENTS or case.get("staff") == "approve", '
            'f"{case[\'id\']}: needs approval, so it cannot be an expected refund (unless the case says staff approve it)"')

path = Path("tests/test_eval_cases.py")
if not path.exists():
    raise SystemExit("tests/test_eval_cases.py was not found. Run this from the project folder (the one that contains 'tests').")
text = path.read_text(encoding="utf-8")
done = []

match = re.search(r"(ALLOWED_KEYS\s*=\s*\{)(.*?)(\})", text, re.DOTALL)
if not match:
    raise SystemExit("Could not find the list of allowed fields. Open tests/test_eval_cases.py, find ALLOWED_KEYS and add "
                     + ", ".join(f'"{k}"' for k in NEEDED) + " to it by hand.")
missing = [key for key in NEEDED if f'"{key}"' not in match.group(2)]
if missing:
    body = match.group(2).rstrip().rstrip(",") + ", " + ", ".join(f'"{key}"' for key in missing)
    text = text[:match.start()] + match.group(1) + body + match.group(3) + text[match.end():]
    done.append("added " + ", ".join(missing) + " to the allowed fields")

if 'case.get("staff") == "approve"' not in text:
    if OLD_RULE in text:
        text = text.replace(OLD_RULE, NEW_RULE, 1)
        done.append("loosened the expected-refund limit rule for cases where staff approve")
    else:
        print("NOTE: could not find the 'needs approval' rule in tests/test_eval_cases.py. If a test later says an expected refund "
              "needs approval, add:  or case.get(\"staff\") == \"approve\"  to that assert by hand.")

if done:
    path.write_text(text, encoding="utf-8")
    print("Done: " + "; ".join(done) + ".")
else:
    print("Already done: nothing to change.")
