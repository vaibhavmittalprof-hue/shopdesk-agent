"""
Show how the size of each model call grows during a conversation.   No model calls, no cost.

    python -m evals.context_growth evals/results/<file>.json <case_id> [run_number]

It reads the trace files of one saved run and prints the input tokens of every model call.
Most of every call is the FIXED part (system prompt + tool menu), which is re-sent each time.
"""
import json
import sys
from pathlib import Path


def read_calls(trace_paths):
    """Every model call of a run, in order: (customer turn, step, input tokens, output tokens)."""
    calls = []
    for turn, path in enumerate(trace_paths, start=1):
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event["event"] == "model_call":
                calls.append((turn, event["step"], event["input_tokens"], event["output_tokens"]))
    return calls


def summarize(calls):
    """Numbers that explain where the tokens went."""
    if not calls:
        return {}
    base = calls[0][2]                                   # the very first call: fixed part + one short message
    total_in = sum(c[2] for c in calls)
    fixed = base * len(calls)
    return {"calls": len(calls), "first_call": base, "last_call": calls[-1][2], "total_input": total_in,
            "fixed_share": min(1.0, fixed / total_in) if total_in else 0.0,
            "growth_per_call": (calls[-1][2] - base) / max(len(calls) - 1, 1)}


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    case_id = sys.argv[2]
    run_number = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    record = next((r for r in data["results"] if r["case_id"] == case_id and r["run"] == run_number), None)
    if record is None:
        raise SystemExit(f"No run {run_number} of '{case_id}' in that file.")

    calls = read_calls(record["traces"])
    print(f"{case_id} run {run_number}: {len(record['traces'])} customer messages, {len(calls)} model calls\n")
    print(f"{'turn':>5}{'step':>6}{'input tokens':>15}{'(change)':>10}{'output':>9}")
    previous = None
    for turn, step, tokens_in, tokens_out in calls:
        change = f"{tokens_in - previous:+d}" if previous is not None else ""
        print(f"{turn:>5}{step:>6}{tokens_in:>15}{change:>10}{tokens_out:>9}")
        previous = tokens_in

    s = summarize(calls)
    print(f"\nfirst call {s['first_call']} tokens -> last call {s['last_call']} tokens "
          f"(+{s['growth_per_call']:.0f} per call on average)")
    print(f"the FIXED part (prompt + tool menu) was about {s['fixed_share']:.0%} of all {s['total_input']} input tokens")
    print("so a long conversation costs more per call, but a short one is mostly the fixed part.")


if __name__ == "__main__":
    main()
