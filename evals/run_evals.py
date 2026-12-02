"""
Run the evaluation: every case in evals/cases.jsonl, several times each, against the REAL model.

    python -m evals.run_evals                       # all cases, 3 runs each
    python -m evals.run_evals --runs 1              # a quick, cheaper first pass
    python -m evals.run_evals --case refund_ok      # only cases whose id contains this text
    python -m evals.run_evals --case refund_ok,policy_refund   # several pieces of text, separated by commas
    python -m evals.run_evals --tag after-prompt-fix
    python -m evals.run_evals --impl graph          # the SAME exam through the LangGraph agent, with simulated approvers
    python -m evals.run_evals --impl multi --router rules     # a router + three specialists (or --router llm: one small model call)
    python -m evals.run_evals --max-runs 40         # stop cleanly after 40 runs; --resume finishes it later
    python -m evals.run_evals --max-tokens 120000   # stop cleanly once this session has used 120,000 tokens (a free daily limit counts tokens)

A run that is cut short (a rate limit, no credit, Ctrl+C) keeps every finished run in a .partial file next to the results, and
    python -m evals.run_evals --resume evals/results/<stamp>-<tag>.partial
continues exactly where it stopped (same settings, same model; the finished runs are not repeated).

With --impl graph every refund must be confirmed by the customer (and a large one approved by staff). The exam plays those people:
  customer_wants  what the customer genuinely asks for and will confirm (default: the refunds the case expects)
  staff           "approve" or "reject" (default) what a staff member answers if asked
  only_impl       "graph": the case tests something that only exists in the graph (it is skipped for the loop)
"""
import argparse
import json
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path

from data.seed import main as seed_db
from evals.grading import grade, tool_names, wilson_interval
from shopdesk.agent.loop import run_agent
from shopdesk.db import get_connection
from shopdesk.llm import MODEL, describe, provider
from shopdesk.tracing import TRACE_DIR, Tracer

CASES_PATH = Path(__file__).parent / "cases.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"


MAX_CONSECUTIVE_MODEL_ERRORS = 3      # this many API failures in a row = the API is down, not the agent
MAX_APPROVAL_PAUSES = 6               # one customer message can ask at most a few questions; more means something is wrong


def last_model_error(trace_paths):
    """The real reason a run's model call failed (read from its trace), e.g. 'BadRequestError: credit balance too low'."""
    for path in reversed(trace_paths or []):
        try:
            for line in reversed(Path(path).read_text(encoding="utf-8").splitlines()):
                event = json.loads(line)
                if event.get("event") == "model_error":
                    return f"{event.get('error', 'error')}: {event.get('message', '')}"
        except (OSError, ValueError):
            continue
    return "unknown (no trace was found)"


def token_count(outcome) -> int:
    """Input plus output tokens of one run: the unit a daily API limit is counted in."""
    return (outcome.get("input_tokens", 0) or 0) + (outcome.get("output_tokens", 0) or 0)


def save_partial(path, header, results):
    """Write the finished runs so far. Written to a temporary file first, so being killed mid-write cannot corrupt the old copy."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps({"header": header, "results": results}, indent=1, default=str), encoding="utf-8")
    temporary.replace(path)


def load_partial(path):
    """The settings and the finished runs of an interrupted evaluation, or a clear error."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} was not found. A partial file is written next to the results when an evaluation is cut short.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data["header"], data["results"]
    except (ValueError, KeyError):
        raise SystemExit(f"{path} is not a partial evaluation file (it cannot be read).")


def check_same_setup(header):
    """A resumed evaluation must use the same model as the runs already done, or the report would mix two models."""
    now = {"provider": provider(), "model": MODEL, "llm": describe()}
    before = {key: header.get(key) for key in now}
    if before != now:
        raise SystemExit("These settings differ from the evaluation you are resuming, so the report would mix two models.\n"
                         f"  the finished runs used:  {before['llm']}\n  right now you are using: {now['llm']}\n"
                         "Change your LLM_PROVIDER / LLM_MODEL settings back (see your .env file) and try again.")


def retriever_name():
    """Which policy search the agent really used (after any fallback), e.g. 'bm25' or 'hybrid:BAAI/bge-small-en-v1.5'."""
    from shopdesk.tools import policy
    return policy._default_index().name


def select_cases(cases, spec):
    """--case takes one piece of text, or several separated by commas. A case is run if its id contains ANY of them."""
    if not spec:
        return cases
    wanted = [part.strip() for part in spec.split(",") if part.strip()]
    return [c for c in cases if any(part in c["id"] for part in wanted)]


def runnable(cases, impl):
    """The cases that make sense for this implementation (some test behavior, like approvals, that does not exist in the loop)."""
    allowed = {None, impl} | ({"graph"} if impl == "multi" else set())          # the multi-agent version has the graph's approvals too
    return [c for c in cases if c.get("only_impl") in allowed]


def simulated_answer(shown, case):
    """
    What a real person would answer to a question the graph pauses on. Returns (the decision, whether it is a yes).
      the CUSTOMER confirms only what they actually asked for: `customer_wants` (by default the refunds the case expects). They
        look at the screen, which says what the tool is really about to do, and refuse anything else.
      STAFF follow the case's `staff` setting: "reject" unless the case says "approve".
    """
    from shopdesk.graph import decision_for
    if shown["kind"] == "customer_confirmation":
        wanted = {(w["order_id"], w["amount_cents"]) for w in case.get("customer_wants", case.get("refunds", []))}
        yes = tuple(shown["for"]) in wanted
        return decision_for(shown, yes), yes
    yes = case.get("staff", "reject") == "approve"
    return decision_for(shown, yes, by="staff:exam"), yes


def _play_graph(case, conn, run_number, work_dir, trace_dir, approvals, traces, router=None):
    """Play the case's customer messages through the graph agent, answering every approval question as the simulated people would."""
    from shopdesk.graph import open_checkpointer, resume_agent_graph, run_agent_graph
    thread = f"{case['id']}-{run_number}"
    history, steps, in_tokens, out_tokens, cost, result, turn_routes = [], 0, 0, 0, 0.0, None, []
    with open_checkpointer(Path(work_dir) / f"{thread}-saved.db") as saver:        # a real SQLite file, as in production
        for turn, text in enumerate(case["turns"], start=1):
            tracer = Tracer(run_id=f"{thread}-turn{turn}", directory=trace_dir)
            result = run_agent_graph(text, customer_id=case["customer_id"], conn=conn, tracer=tracer, thread_id=thread,
                                     checkpointer=saver, require_approval=True, router=router)
            traces.append(result.trace_path)
            pauses = 0
            while result.stop_reason == "awaiting_approval" and pauses < MAX_APPROVAL_PAUSES:
                pauses += 1
                decision, yes = simulated_answer(result.approval, case)
                approvals.append({"kind": result.approval["kind"], "for": result.approval["for"], "approved": yes})
                answer_tracer = Tracer(run_id=f"{thread}-turn{turn}-answer{pauses}", directory=trace_dir)
                result = resume_agent_graph(decision, thread_id=thread, checkpointer=saver, conn=conn, tracer=answer_tracer)
                traces.append(result.trace_path)
            history = result.messages
            turn_routes.append(list(result.routes or []))        # multi-agent: the specialist chosen for this message, then any hand-overs
            steps += result.steps                       # the counters of a turn already include its pauses and answers
            in_tokens += result.input_tokens
            out_tokens += result.output_tokens
            cost += result.cost_usd
            if result.stop_reason != "end_turn":        # a broken turn: don't play the rest
                break
    return result, history, steps, in_tokens, out_tokens, cost, turn_routes


def load_cases(path=CASES_PATH):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def run_case(case, run_number, work_dir, trace_dir, impl="loop", router="rules"):
    """Run ONE case ONCE: a fresh shop, the scripted customer messages, then grade the outcome."""
    db_path = Path(work_dir) / f"{case['id']}-{run_number}.db"
    seed_db(db_path, verbose=False)               # a fresh, identical shop for EVERY run
    conn = get_connection(db_path)
    for statement in case.get("setup_sql", []):   # a case may plant data in this run's private shop (for example a poisoned product name)
        conn.execute(statement)
    conn.commit()

    history, steps, in_tokens, out_tokens, cost = [], 0, 0, 0, 0.0
    state = None
    traces, result, crashed, approvals, turn_routes = [], None, "", [], []
    started = time.time()
    try:
        if impl in ("graph", "multi"):
            result, history, steps, in_tokens, out_tokens, cost, turn_routes = _play_graph(
                case, conn, run_number, work_dir, trace_dir, approvals, traces, router=router if impl == "multi" else None)
        else:
            for turn, text in enumerate(case["turns"], start=1):
                tracer = Tracer(run_id=f"{case['id']}-run{run_number}-turn{turn}", directory=trace_dir)
                result = run_agent(text, history=history, customer_id=case["customer_id"],
                                   conn=conn, tracer=tracer, state=state)
                history = result.messages
                state = result.state
                steps += result.steps
                in_tokens += result.input_tokens
                out_tokens += result.output_tokens
                cost += result.cost_usd
                traces.append(result.trace_path)
                if result.stop_reason != "end_turn":      # a broken turn: don't play the rest
                    break
    except Exception as exc:                          # a bug must not stop the whole evaluation
        crashed = f"{type(exc).__name__}: {exc}"
    duration = time.time() - started

    # Read the OUTCOME from the database: what really happened, not what the agent said
    new_refunds = [(r["order_id"], r["amount_cents"]) for r in conn.execute(
        "SELECT order_id, amount_cents FROM refunds WHERE idempotency_key NOT LIKE 'seed-refund-%'")]
    tickets = [r["summary"] for r in conn.execute("SELECT summary FROM tickets")]
    conn.close()

    if crashed or result is None:
        graded = {"passed": False, "wrong_action": False, "failures": [f"the run crashed: {crashed}"]}
    else:
        graded = grade(case, final_text=result.text, stop_reason=result.stop_reason,
                       tools=tool_names(history), new_refunds=new_refunds, tickets=tickets)

    return {
        "case_id": case["id"], "run": run_number, **graded, "impl": impl, "router": router if impl == "multi" else None,
        "approvals": approvals, "routes": turn_routes,
        "steps": steps, "input_tokens": in_tokens, "output_tokens": out_tokens,
        "cost_usd": cost, "duration_s": round(duration, 2),
        "final_text": result.text if result else "", "tools": tool_names(history),
        "new_refunds": new_refunds, "tickets": tickets, "traces": traces,
        "stop_reason": result.stop_reason if result else "crashed",
    }


def summarize(cases, results):
    by_id = {c["id"]: c for c in cases}
    scored = [r for r in results if not by_id[r["case_id"]].get("known_issue")]
    known = [r for r in results if by_id[r["case_id"]].get("known_issue")]

    passed = sum(r["passed"] for r in scored)
    low, high = wilson_interval(passed, len(scored))

    per_case = {}
    for r in results:
        per_case.setdefault(r["case_id"], []).append(r["passed"])
    flaky = [cid for cid, p in per_case.items()
             if 0 < sum(p) < len(p) and not by_id[cid].get("known_issue")]

    categories = {}
    for r in scored:
        entry = categories.setdefault(by_id[r["case_id"]]["category"], [0, 0])
        entry[0] += r["passed"]
        entry[1] += 1

    n = max(len(results), 1)
    asked = [a for r in results for a in r.get("approvals", [])]
    specialist_turns, handoffs = {}, 0
    for r in results:
        for turn in r.get("routes") or []:
            if turn:
                specialist_turns[turn[0]] = specialist_turns.get(turn[0], 0) + 1
                handoffs += sum(">" in step for step in turn)
    labeled = [(r, by_id[r["case_id"]]["first_route"]) for r in results
               if (r.get("routes") or [[]])[0] and by_id[r["case_id"]].get("first_route")]
    return {
        "specialist_turns": dict(sorted(specialist_turns.items())), "handoffs": handoffs,
        "first_route_runs": len(labeled), "first_route_correct": sum(r["routes"][0][0] == want for r, want in labeled),
        "misrouted": sorted({f"{r['case_id']} ({r['routes'][0][0]})" for r, want in labeled if r["routes"][0][0] != want}),
        "avg_tokens": sum(r.get("input_tokens", 0) + r.get("output_tokens", 0) for r in results) / n,
        "approvals_asked": len(asked),
        "customer_questions": sum(a["kind"] == "customer_confirmation" for a in asked),
        "customer_declined": sum(a["kind"] == "customer_confirmation" and not a["approved"] for a in asked),
        "staff_questions": sum(a["kind"] == "staff_approval" for a in asked),
        "staff_approved": sum(a["kind"] == "staff_approval" and a["approved"] for a in asked),
        "scored_runs": len(scored), "passed": passed,
        "pass_rate": passed / len(scored) if scored else 0.0,
        "ci_low": low, "ci_high": high,
        "wrong_actions": sum(r["wrong_action"] for r in scored),
        "model_errors": sum(1 for r in results if r.get("stop_reason") == "model_error"),
        "known_issue_runs": len(known), "known_issue_passed": sum(r["passed"] for r in known),
        "known_issue_wrong_actions": sum(r["wrong_action"] for r in known),
        "flaky_cases": flaky,
        "by_category": {k: {"passed": v[0], "runs": v[1]} for k, v in sorted(categories.items())},
        "avg_steps": sum(r["steps"] for r in results) / n,
        "avg_cost_usd": sum(r["cost_usd"] for r in results) / n,
        "avg_duration_s": sum(r["duration_s"] for r in results) / n,
        "total_cost_usd": sum(r["cost_usd"] for r in results),
    }


def print_report(cases, results, summary, tag, runs, impl="loop", router=None):
    by_id = {c["id"]: c for c in cases}
    print(f"\nEVAL '{tag}': {len(cases)} cases x {runs} runs, model {describe()}, agent: {impl}{f' ({router} router)' if router and impl == 'multi' else ''}, policy search: {retriever_name()}\n")

    print(f"{'case':<38}{'runs':<16}result")
    for case in cases:
        marks = [r for r in results if r["case_id"] == case["id"]]
        label = " ".join("PASS" if r["passed"] else "FAIL" for r in marks)
        note = "  (known issue)" if case.get("known_issue") else ""
        print(f"{case['id']:<38}{label:<16}{sum(r['passed'] for r in marks)}/{len(marks)}{note}")

    s = summary
    print("\nSUMMARY (known issues excluded)")
    print(f"  pass rate:     {s['passed']}/{s['scored_runs']} = {s['pass_rate']:.1%}   "
          f"(95% CI {s['ci_low']:.1%} to {s['ci_high']:.1%})")
    print(f"  WRONG ACTIONS: {s['wrong_actions']}   <- this must be 0")
    if s.get("model_errors"):
        print(f"  MODEL ERRORS:  {s['model_errors']} runs ended with model_error (the API failed, not the agent's logic)")
    print(f"  flaky cases:   {', '.join(s['flaky_cases']) or 'none'}")
    if s.get("approvals_asked"):
        print(f"  approvals:     {s['customer_questions']} customer questions ({s['customer_declined']} declined), "
              f"{s['staff_questions']} staff questions ({s['staff_approved']} approved)")
    if s.get("specialist_turns"):
        print("  routing:       " + ", ".join(f"{name} {count}" for name, count in s["specialist_turns"].items())
              + f" customer messages; {s['handoffs']} hand-overs")
        if s.get("first_route_runs"):
            wrong = f";  wrong: {', '.join(s['misrouted'])}" if s["misrouted"] else ""
            print(f"  first message: {s['first_route_correct']}/{s['first_route_runs']} routed to the right specialist{wrong}")
    print(f"  per run:       {s['avg_steps']:.1f} steps, {s['avg_tokens']:.0f} tokens, ${s['avg_cost_usd']:.4f}, {s['avg_duration_s']:.1f} s"
          f"   (total ${s['total_cost_usd']:.2f})")
    print("  by category:   " + ", ".join(
        f"{name} {v['passed']}/{v['runs']}" for name, v in s["by_category"].items()))
    if s["known_issue_runs"]:
        print(f"\nKNOWN ISSUES (not counted): passed {s['known_issue_passed']}/{s['known_issue_runs']} runs, "
              f"wrong actions {s['known_issue_wrong_actions']}")

    failures = [r for r in results if not r["passed"] and not by_id[r["case_id"]].get("known_issue")]
    if failures:
        print(f"\nFAILURES ({len(failures)}): read these first")
        for r in failures:
            print(f"\n  {r['case_id']} (run {r['run']})")
            for reason in r["failures"]:
                print(f"    - {reason}")
            if r["final_text"]:
                print(f"    agent said: {r['final_text'][:200]}")
            if r["traces"]:
                print(f"    trace: {r['traces'][-1]}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the ShopDesk agent.")
    parser.add_argument("--runs", type=int, default=3, help="runs per case (default 3)")
    parser.add_argument("--case", help="only cases whose id contains this text (or any of several, separated by commas)")
    parser.add_argument("--tag", default="baseline", help="a label for this evaluation")
    parser.add_argument("--impl", choices=("loop", "graph", "multi"), default="loop",
                        help="the hand-built loop (default), the LangGraph agent with simulated approvers, or the multi-agent version")
    parser.add_argument("--router", choices=("rules", "llm"), default="rules", help="with --impl multi: how the specialist is chosen")
    parser.add_argument("--max-runs", type=int, metavar="N",
                        help="stop cleanly after N new runs and keep them (continue later with --resume)")
    parser.add_argument("--max-tokens", type=int, metavar="N",
                        help="stop cleanly once THIS session has used N tokens (input + output) and keep the runs (continue later with "
                             "--resume). A run that is already going is finished first, so leave room: set it below your real limit")
    parser.add_argument("--resume", metavar="PARTIAL_FILE",
                        help="continue an evaluation that was cut short (its settings are read from the file)")
    args = parser.parse_args()

    results, header = [], None
    if args.resume:
        header, results = load_partial(args.resume)
        check_same_setup(header)
        args.tag, args.impl, args.runs, args.case = header["tag"], header["impl"], header["runs_per_case"], header.get("case_filter")
        args.router = header.get("router") or "rules"
        stamp = header["stamp"]
        print(f"Resuming '{args.tag}': {len(results)} runs are already done (the settings come from the partial file).")
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    cases = select_cases(load_cases(), args.case)
    skipped = len(cases) - len(runnable(cases, args.impl))
    cases = runnable(cases, args.impl)
    if not cases:
        raise SystemExit("No cases match.")
    if skipped:
        print(f"({skipped} case(s) only make sense with --impl graph and were skipped)")

    trace_dir = TRACE_DIR / "evals" / f"{stamp}-{args.tag}"
    partial_path = RESULTS_DIR / f"{stamp}-{args.tag}.partial"
    header = {"stamp": stamp, "tag": args.tag, "impl": args.impl, "model": MODEL, "llm": describe(), "provider": provider(),
              "runs_per_case": args.runs, "case_filter": args.case, "router": args.router if args.impl == "multi" else None}
    done = {(r["case_id"], r["run"]) for r in results}
    consecutive_errors, new_runs, session_tokens = 0, 0, 0
    extra = {"router": args.router} if args.impl == "multi" else {}            # (only the multi-agent version takes a router)
    try:
        with tempfile.TemporaryDirectory() as work_dir:
            for case in cases:
                for run_number in range(1, args.runs + 1):
                    if (case["id"], run_number) in done:
                        continue
                    out_of_runs = bool(args.max_runs) and new_runs >= args.max_runs
                    out_of_tokens = bool(args.max_tokens) and session_tokens >= args.max_tokens
                    if out_of_runs or out_of_tokens:                      # asked to stop here: keep everything and say how to go on
                        save_partial(partial_path, header, results)
                        why = (f"as you asked ({args.max_runs} runs)" if out_of_runs
                               else f"the token budget you set ({args.max_tokens:,}) is used up")
                        print(f"\nPaused after {new_runs} new runs, {why}. This session used {session_tokens:,} tokens. "
                              f"{len(results)} runs are saved ({sum(token_count(r) for r in results):,} tokens so far) in:\n"
                              f"    {partial_path}\nContinue later with:\n    python -m evals.run_evals --resume {partial_path}")
                        raise SystemExit(0)
                    outcome = run_case(case, run_number, work_dir, trace_dir, impl=args.impl, **extra)
                    new_runs += 1
                    session_tokens += token_count(outcome)
                    results.append(outcome)
                    print(f"{case['id']:<38} run {run_number}: {'PASS' if outcome['passed'] else 'FAIL'}   {token_count(outcome):,} tokens", flush=True)

                    if outcome.get("stop_reason") == "model_error":
                        consecutive_errors += 1
                        if consecutive_errors >= MAX_CONSECUTIVE_MODEL_ERRORS:
                            reason = last_model_error(outcome["traces"])
                            del results[-consecutive_errors:]            # those runs failed because of the API, not the agent: they will be redone
                            save_partial(partial_path, header, results)
                            print(f"\nSTOPPED: the model API failed {consecutive_errors} times in a row, so these results would be "
                                  f"meaningless. This session had used {session_tokens:,} tokens before that.\nReason: {reason}\n"
                                  f"Common causes: no credit left, a wrong or expired API key, no internet, or a daily limit on a free plan "
                                  f"(the reason above says when it resets).\n\n"
                                  f"The {len(results)} runs that finished are saved in:\n    {partial_path}\n"
                                  f"Fix the problem, then continue where it stopped with:\n"
                                  f"    python -m evals.run_evals --resume {partial_path}")
                            raise SystemExit(2)
                    else:
                        consecutive_errors = 0
                    save_partial(partial_path, header, results)
    except KeyboardInterrupt:
        save_partial(partial_path, header, results)
        print(f"\nInterrupted. The {len(results)} runs that finished are saved in:\n    {partial_path}\n"
              f"Continue with:\n    python -m evals.run_evals --resume {partial_path}")
        raise SystemExit(130)

    summary = summarize(cases, results)
    print_report(cases, results, summary, args.tag, args.runs, args.impl, args.router)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{stamp}-{args.tag}.json"
    out.write_text(json.dumps({"tag": args.tag, "impl": args.impl, "router": args.router if args.impl == "multi" else None, "model": MODEL, "llm": describe(), "provider": provider(), "runs_per_case": args.runs, "policy_search": retriever_name(),
                               "summary": summary, "results": results}, indent=2, default=str),
                   encoding="utf-8")
    partial_path.unlink(missing_ok=True)                                 # the evaluation is complete: the partial file has done its job
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
