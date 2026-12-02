"""
Compare two saved evaluations, case by case, on the cases that BOTH of them ran.

    python -m evals.compare evals/results/<before>.json evals/results/<after>.json

Cases only one of the files contains are left out (and counted), so comparing a small sample on one model with a
full evaluation on another is fair: you only see the cases that were actually run twice.
"""
import json
import sys
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pass_counts(data):
    counts = {}
    for r in data["results"]:
        entry = counts.setdefault(r["case_id"], [0, 0])
        entry[0] += r["passed"]
        entry[1] += 1
    return counts


def label(data):
    """A short description of what produced a results file (older files only know the model name)."""
    impl = f", {data['impl']} agent" if data.get("impl") else ""
    if data.get("router"):
        impl = f", {data['impl']} agent, {data['router']} router"
    return f"{data.get('tag', '?')} ({data.get('llm') or data.get('model') or 'unknown model'}{impl})"


def totals(data, case_ids):
    runs = [r for r in data["results"] if r["case_id"] in case_ids]
    n = max(len(runs), 1)
    costs = [r.get("cost_usd") for r in runs]
    return {"runs": len(runs), "passed": sum(r["passed"] for r in runs),
            "wrong_actions": sum(bool(r.get("wrong_action")) for r in runs),
            "avg_steps": sum(r.get("steps", 0) for r in runs) / n,
            "avg_seconds": sum(r.get("duration_s", 0) for r in runs) / n,
            "avg_cost": sum(c or 0 for c in costs) / n}


def compare(before, after):
    a, b = pass_counts(before), pass_counts(after)
    common = sorted(set(a) & set(b))
    rows = []
    for case_id in common:
        (pa, na), (pb, nb) = a[case_id], b[case_id]
        fa, fb = pa / na, pb / nb
        rows.append({"case_id": case_id, "before": f"{pa}/{na}", "after": f"{pb}/{nb}",
                     "change": "BETTER" if fb > fa else "WORSE" if fb < fa else ""})
    return {"rows": rows, "left_out_before": len(set(a) - set(b)), "left_out_after": len(set(b) - set(a)),
            "before": totals(before, set(common)), "after": totals(after, set(common))}


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    before, after = load(sys.argv[1]), load(sys.argv[2])
    result = compare(before, after)

    print(f"before: {label(before)}\nafter:  {label(after)}\n")
    print(f"Compared {len(result['rows'])} cases that both files ran "
          f"({result['left_out_before']} only in the first file and {result['left_out_after']} only in the second were left out).\n")
    print(f"  {'case':<44}{'before':<9}{'after':<9}")
    for row in result["rows"]:
        print(f"  {row['case_id']:<44}{row['before']:<9}{row['after']:<9}{row['change']}")

    tb, ta = result["before"], result["after"]
    if tb["runs"] and ta["runs"]:
        print(f"\n  pass rate:     {tb['passed']}/{tb['runs']} = {tb['passed'] / tb['runs']:.0%}   ->   "
              f"{ta['passed']}/{ta['runs']} = {ta['passed'] / ta['runs']:.0%}")
        print(f"  wrong actions: {tb['wrong_actions']}  ->  {ta['wrong_actions']}")
        print(f"  avg steps/run: {tb['avg_steps']:.1f}  ->  {ta['avg_steps']:.1f}")
        print(f"  avg time/run:  {tb['avg_seconds']:.1f} s  ->  {ta['avg_seconds']:.1f} s")
        print(f"  avg cost/run:  ${tb['avg_cost']:.4f}  ->  ${ta['avg_cost']:.4f}")
        if min(tb["runs"], ta["runs"]) < 20:
            print("\n  Careful: with so few runs, one case flipping is noise, not a trend.")
    else:
        print("\n  The two files have no case in common.")


if __name__ == "__main__":
    main()
