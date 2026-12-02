"""
HOW GOOD IS THE ROUTER?   Does it send each message to the specialist who should handle it?

    python -m evals.router_eval            the plain-code rules router: free, instant, no API
    python -m evals.router_eval --llm      also the model router: one short call per message (about 300 tokens each; the 87 messages
                                           use roughly 26,000 tokens, which fits a free daily limit)

Two sets of messages, and they mean very different things:
  THE EXAM'S FIRST MESSAGES   (needs `first_route` labels: python update_cases_m9.py)  IN-SAMPLE. The rules were written while looking
                              at these, so a high score here proves little.
  HELD-OUT MESSAGES           (evals/router_holdout.py)  written afterwards and labeled before measuring; the rules were never tuned on
                              them. This is the number to believe.
"""
import sys

from evals.router_holdout import HOLDOUT
from evals.run_evals import load_cases
from shopdesk.agent import loop
from shopdesk.multi import router as routing

MAX_CONSECUTIVE_FAILURES = 3


def exam_items(cases):
    return [{"id": c["id"], "text": c["turns"][0], "expected": c["first_route"]} for c in cases if c.get("first_route")]


def holdout_items():
    return [{"id": f"held-out {i:02d}", "text": text, "expected": want} for i, (text, want) in enumerate(HOLDOUT, start=1)]


def evaluate_rules(items):
    return [(item, routing.route_by_rules(item["text"])) for item in items]


def evaluate_model(items):
    """
    ([(item, route or None)], tokens used, why it stopped early or None). A route of None means the model's answer could not be read
    (the real agent would then fall back to the rules). Stops early, keeping what it has, if the API keeps failing.
    """
    rows, tokens, failures = [], 0, 0
    for item in items:
        try:
            response = routing.ask_model(item["text"], "", "")
        except Exception as exc:                                    # a rate limit, no credit, no internet...
            failures += 1
            if failures >= MAX_CONSECUTIVE_FAILURES:
                return rows, tokens, f"{type(exc).__name__}: {str(exc)[:200]}"
            continue
        failures = 0
        usage = getattr(response, "usage", None)
        tokens += (getattr(usage, "input_tokens", 0) or 0) + (getattr(usage, "output_tokens", 0) or 0)
        rows.append((item, routing.parse_route(loop._text_of(response))))
    return rows, tokens, None


def accuracy(rows):
    return sum(route == item["expected"] for item, route in rows), len(rows)


def print_section(title, note, rules_rows, model_result=None):
    right, total = accuracy(rules_rows)
    print(f"\n{title} ({total} messages)\n  {note}")
    print(f"  rules router:  {right}/{total} = {right / max(total, 1):.1%} correct")
    model_rows = []
    if model_result is not None:
        model_rows, tokens, stopped = model_result
        m_right, m_total = accuracy(model_rows)
        print(f"  model router:  {m_right}/{m_total} = {m_right / max(m_total, 1):.1%} correct   ({tokens:,} tokens used)")
        if stopped:
            print(f"                 STOPPED EARLY, {total - m_total} messages not asked: {stopped}")
    by_model = {item["id"]: route for item, route in model_rows}
    wrong = [item for item, route in rules_rows if route != item["expected"]]
    wrong += [item for item, route in model_rows if route != item["expected"] and item not in wrong]
    if wrong:
        print(f"\n  {'message':<64}{'should be':<10}{'rules':<9}" + ("model" if model_result is not None else ""))
        rules_by_id = {item["id"]: route for item, route in rules_rows}
        for item in wrong:
            shown = (item["text"] if len(item["text"]) <= 60 else item["text"][:57] + "...")
            line = f"  {shown:<64}{item['expected']:<10}{rules_by_id[item['id']]:<9}"
            if model_result is not None:
                line += str(by_model.get(item["id"], "(not asked)"))
            print(line)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    with_model = "--llm" in argv
    sections = []
    exam = exam_items(load_cases())
    if exam:
        sections.append(("THE EXAM'S FIRST MESSAGES", "IN-SAMPLE: the rules were written while looking at these, so a high score proves little.", exam))
    else:
        print("(The exam has no first_route labels yet: run  python update_cases_m9.py  to include it.)")
    sections.append(("HELD-OUT MESSAGES", "written afterwards, labeled before measuring, never used to tune the rules: this is the number to believe.", holdout_items()))
    for title, note, items in sections:
        print_section(title, note, evaluate_rules(items), evaluate_model(items) if with_model else None)
    if not with_model:
        print("\n(Add --llm to also measure the model router; it uses about 300 tokens per message.)")


if __name__ == "__main__":
    main()
