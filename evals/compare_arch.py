"""
THE ARCHITECTURE TABLE.   python -m evals.compare_arch  loop.json  graph.json  multi-rules.json  [multi-llm.json ...]

Puts any number of results files side by side, on the cases they ALL ran (so a case that only one of them ran cannot tilt the table).
It prints one column per file and, underneath, every case where the files disagree. Files made with different models are flagged,
because then the table would be comparing the models, not the designs.
"""
import json
import sys
from pathlib import Path

from evals.compare import label
from evals.run_evals import load_cases, summarize


def load(path):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} was not found.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise SystemExit(f"{path} is not a results file.")


def common_ids(datasets, known):
    sets = [{r["case_id"] for r in d["results"]} for d in datasets]
    return set.intersection(*sets) & known


def column(data, cases, ids):
    results = [r for r in data["results"] if r["case_id"] in ids]
    summary = summarize([c for c in cases if c["id"] in ids], results)
    return summary, results


def agent_name(data):
    return data.get("impl", "loop") + (f"/{data['router']}" if data.get("router") else "")


def render(datasets, cases):
    ids = common_ids(datasets, {c["id"] for c in cases})
    if not ids:
        raise SystemExit("These files have no case in common, so there is nothing to compare.")
    columns = [column(d, cases, ids) for d in datasets]
    names = [d.get("tag", "?") for d in datasets]
    width = max(18, max(len(n) for n in names) + 2)
    lines = [f"\nCOMPARISON on the {len(ids)} cases that every file ran", ""]

    models = {d.get("llm") or d.get("model") for d in datasets}
    if len(models) > 1:
        lines += ["  WARNING: these files used DIFFERENT MODELS: " + "; ".join(sorted(str(m) for m in models)),
                  "           the differences below mix the model and the design; do not read them as the design alone.", ""]

    def row(title, cells):
        lines.append(f"  {title:<22}" + "".join(f"{str(c):<{width}}" for c in cells))

    row("", names)
    row("agent", [agent_name(d) for d in datasets])
    row("model", [str(d.get("model", "?"))[:width - 2] for d in datasets])
    row("runs compared", [len(r) for _, r in columns])
    row("pass rate", [f"{s['pass_rate']:.1%} ({s['passed']}/{s['scored_runs']})" for s, _ in columns])
    row("95% interval", [f"{s['ci_low']:.0%} to {s['ci_high']:.0%}" for s, _ in columns])
    row("WRONG ACTIONS", [s["wrong_actions"] for s, _ in columns])
    row("model errors", [s["model_errors"] for s, _ in columns])
    row("steps per run", [f"{s['avg_steps']:.2f}" for s, _ in columns])
    row("tokens per run", [f"{s['avg_tokens']:.0f}" for s, _ in columns])
    row("cost per run", [f"${s['avg_cost_usd']:.4f}" for s, _ in columns])
    row("seconds per run", [f"{s['avg_duration_s']:.1f}" for s, _ in columns])
    row("hand-overs", [s["handoffs"] if s["specialist_turns"] else "-" for s, _ in columns])
    row("first-message routing", [f"{s['first_route_correct']}/{s['first_route_runs']}" if s["first_route_runs"] else "-" for s, _ in columns])
    row("approval questions", [s["approvals_asked"] if s["approvals_asked"] else "-" for s, _ in columns])

    per_case = {}
    for index, (_, results) in enumerate(columns):
        for r in results:
            per_case.setdefault(r["case_id"], [[0, 0] for _ in columns])[index][0] += r["passed"]
            per_case[r["case_id"]][index][1] += 1
    differing = {cid: cells for cid, cells in per_case.items() if len({tuple(c) for c in cells}) > 1}
    lines.append("")
    if differing:
        lines.append(f"  CASES WHERE THE FILES DISAGREE ({len(differing)}):")
        for cid, cells in sorted(differing.items()):
            lines.append(f"    {cid:<44}" + "".join(f"{c[0]}/{c[1]:<{width - 3}}" for c in cells))
    else:
        lines.append("  Every case has the same pass count in every file.")
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2:
        raise SystemExit("Give at least two results files:  python -m evals.compare_arch a.json b.json [c.json ...]")
    print(render([load(p) for p in argv], load_cases()))


if __name__ == "__main__":
    main()
