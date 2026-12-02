"""The exam harness in multi-agent mode (--impl multi): routing is recorded, the router is remembered across a resume, and --max-runs pauses cleanly."""
import json

import pytest

pytest.importorskip("langgraph")

from evals import run_evals                                              # noqa: E402
from evals.compare import label                                          # noqa: E402
from evals.run_evals import print_report, run_case, runnable, summarize  # noqa: E402
from tests.test_agent_loop import text_block, tool_block                 # noqa: E402
from tests.test_agent_reliability import fake_model, reply               # noqa: E402

REFUND_CASE = {"id": "t_refund", "category": "refund_ok", "customer_id": 2, "first_route": "refunds",
               "turns": ["I'd like a refund for order 1001, it was the wrong size.", "Yes, please go ahead."],
               "refunds": [{"order_id": 1001, "amount_cents": 5000}], "must_call": ["issue_refund"]}


def final(text):
    return reply([text_block(text)], "end_turn")


def tool(call_id, name, args):
    return reply([tool_block(call_id, name, args)], "tool_use")


ISSUE = {"order_id": 1001, "amount_cents": 5000, "reason": "wrong size"}
RULES_SCRIPT = [tool("c1", "check_refund_eligibility", {"order_id": 1001}), final("Shall I refund $50.00?"),
                tool("r1", "issue_refund", ISSUE), final("Done: $50.00 refunded.")]


def play(case, tmp_path, router="rules", impl="multi"):
    return run_case(case, 1, tmp_path, tmp_path / "traces", impl=impl, router=router)


# ---------- one case ----------

def test_a_case_through_the_specialists_records_who_handled_each_message(monkeypatch, tmp_path):
    fake_model(monkeypatch, RULES_SCRIPT)
    outcome = play(REFUND_CASE, tmp_path)
    assert outcome["passed"] is True and outcome["new_refunds"] == [(1001, 5000)]
    assert outcome["impl"] == "multi" and outcome["router"] == "rules" and outcome["routes"] == [["refunds"], ["refunds"]]
    assert [a["kind"] for a in outcome["approvals"]] == ["customer_confirmation"]          # the approvals work under specialists too


def test_the_model_router_is_used_when_asked_and_its_calls_are_counted(monkeypatch, tmp_path):
    fake_model(monkeypatch, [final("refunds"), *RULES_SCRIPT[:2], final("refunds"), *RULES_SCRIPT[2:]])
    outcome = play(REFUND_CASE, tmp_path, router="llm")
    assert outcome["passed"] is True and outcome["router"] == "llm" and outcome["routes"] == [["refunds"], ["refunds"]]
    assert outcome["input_tokens"] == 6 * 1000                                              # 2 router calls + 4 agent calls, 1000 each


def test_the_loop_and_the_plain_graph_record_no_routing(monkeypatch, tmp_path):
    fake_model(monkeypatch, RULES_SCRIPT)
    assert play(REFUND_CASE, tmp_path, impl="graph")["routes"] == [[], []] and play(REFUND_CASE, tmp_path, impl="graph")["router"] is None


def test_cases_that_need_the_graphs_approvals_also_run_in_the_multi_agent_version():
    cases = [{"id": "a"}, {"id": "b", "only_impl": "graph"}, {"id": "c", "only_impl": "loop"}]
    assert [c["id"] for c in runnable(cases, "multi")] == ["a", "b"] and [c["id"] for c in runnable(cases, "graph")] == ["a", "b"]


# ---------- counting ----------

def result(case_id, routes, **extra):
    return {"case_id": case_id, "run": 1, "passed": True, "wrong_action": False, "failures": [], "steps": 2, "cost_usd": 0.0, "duration_s": 0.0,
            "stop_reason": "end_turn", "approvals": [], "routes": routes, "input_tokens": 900, "output_tokens": 100, **extra}


CASES = [dict(REFUND_CASE, id="a", first_route="refunds"), dict(REFUND_CASE, id="b", first_route="policy"),
         dict(REFUND_CASE, id="c", first_route="orders"), dict(REFUND_CASE, id="d", first_route=None)]


def test_the_summary_counts_specialists_hand_overs_tokens_and_first_message_accuracy():
    results = [result("a", [["refunds"], ["refunds"]]), result("b", [["refunds"]]), result("c", [["orders", "orders>refunds"]]),
               result("d", [["policy"]])]
    s = summarize(CASES, results)
    assert s["specialist_turns"] == {"orders": 1, "policy": 1, "refunds": 3} and s["handoffs"] == 1
    assert (s["first_route_runs"], s["first_route_correct"], s["misrouted"]) == (3, 2, ["b (refunds)"])       # case d has no label: not counted
    assert s["avg_tokens"] == 1000


def test_a_run_without_routing_adds_nothing_to_the_routing_numbers():
    s = summarize(CASES, [result("a", []), result("b", [])])
    assert s["specialist_turns"] == {} and s["handoffs"] == 0 and s["first_route_runs"] == 0 and s["misrouted"] == []


def test_the_report_shows_the_agent_the_routing_and_the_tokens(capsys, monkeypatch):
    monkeypatch.setattr(run_evals, "retriever_name", lambda: "bm25")
    results = [result("a", [["refunds"]]), result("b", [["refunds"]])]
    print_report(CASES[:2], results, summarize(CASES[:2], results), "t", 1, "multi", "rules")
    out = capsys.readouterr().out
    assert "agent: multi (rules router)" in out and "routing:       refunds 2 customer messages; 0 hand-overs" in out
    assert "first message: 1/2 routed to the right specialist;  wrong: b (refunds)" in out and "1000 tokens" in out


def test_a_results_file_says_which_router_made_it():
    assert label({"tag": "m", "llm": "x", "impl": "multi", "router": "llm"}) == "m (x, multi agent, llm router)"


# ---------- the command line ----------

@pytest.fixture
def cli(monkeypatch, tmp_path):
    monkeypatch.setattr(run_evals, "load_cases", lambda: [dict(REFUND_CASE, id="case_a"), dict(REFUND_CASE, id="case_b")])
    monkeypatch.setattr(run_evals, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(run_evals, "TRACE_DIR", tmp_path / "traces")
    monkeypatch.setattr(run_evals, "retriever_name", lambda: "bm25")
    seen = []

    def fake_run_case(case, run_number, work_dir, trace_dir, impl="loop", router="rules"):
        seen.append((case["id"], run_number, impl, router))
        return {**result(case["id"], [["refunds"]]), "run": run_number, "tools": [], "new_refunds": [], "tickets": [], "traces": [], "final_text": ""}

    monkeypatch.setattr(run_evals, "run_case", fake_run_case)

    def go(*args):
        monkeypatch.setattr("sys.argv", ["run_evals", *args])
        try:
            run_evals.main()
            return 0
        except SystemExit as exc:
            return exc.code
    go.seen, go.results = seen, tmp_path / "results"
    return go


def test_the_command_line_passes_the_router_only_to_the_multi_agent_version(cli):
    assert cli("--runs", "1", "--impl", "multi", "--router", "llm", "--tag", "m") == 0
    assert {(i, r) for _, _, i, r in cli.seen} == {("multi", "llm")}
    cli.seen.clear()
    cli("--runs", "1", "--impl", "graph", "--tag", "g")
    assert {(i, r) for _, _, i, r in cli.seen} == {("graph", "rules")}                    # the default is simply never used by the graph
    saved = {json.loads(p.read_text())["tag"]: json.loads(p.read_text()) for p in cli.results.glob("*.json")}
    assert saved["m"]["router"] == "llm" and saved["m"]["impl"] == "multi" and saved["g"]["router"] is None


def test_max_runs_pauses_cleanly_and_resume_finishes_with_the_same_router(cli, capsys):
    assert cli("--runs", "2", "--impl", "multi", "--router", "llm", "--tag", "m", "--max-runs", "3") == 0
    out = capsys.readouterr().out
    (partial,) = cli.results.glob("*.partial")
    assert len(cli.seen) == 3 and "Paused after 3 new runs" in out and f"--resume {partial}" in out and "tokens so far" in out
    assert not list(cli.results.glob("*.json"))
    cli.seen.clear()
    assert cli("--resume", str(partial)) == 0
    assert cli.seen == [("case_b", 2, "multi", "llm")]                                    # only the missing run, with the SAME router
    (report,) = cli.results.glob("*.json")
    assert len(json.loads(report.read_text())["results"]) == 4 and not list(cli.results.glob("*.partial"))


def test_max_runs_that_is_exactly_enough_does_not_pause(cli):
    assert cli("--runs", "2", "--tag", "t", "--max-runs", "4") == 0
    assert len(cli.seen) == 4 and len(list(cli.results.glob("*.json"))) == 1 and not list(cli.results.glob("*.partial"))


def test_a_pause_can_be_extended_in_steps_until_the_evaluation_is_complete(cli):
    cli("--runs", "2", "--tag", "t", "--max-runs", "1")
    for _ in range(3):
        (partial,) = cli.results.glob("*.partial")
        cli("--resume", str(partial), "--max-runs", "1")
    assert len(cli.seen) == 4 and len(list(cli.results.glob("*.json"))) == 1


# ---------- the token budget (a free daily limit counts TOKENS, and runs differ a lot in size) ----------

def test_the_token_budget_stops_cleanly_before_the_next_run_once_it_is_used_up(cli, capsys):
    assert cli("--runs", "2", "--tag", "t", "--max-tokens", "2500") == 0                       # each fake run uses 1000 tokens
    out = capsys.readouterr().out
    (partial,) = cli.results.glob("*.partial")
    assert len(cli.seen) == 3 and "Paused after 3 new runs" in out and "token budget you set (2,500) is used up" in out
    assert "This session used 3,000 tokens" in out and f"--resume {partial}" in out and not list(cli.results.glob("*.json"))


def test_each_runs_tokens_are_shown_as_it_finishes(cli, capsys):
    cli("--runs", "1", "--tag", "t")
    assert "run 1: PASS   1,000 tokens" in capsys.readouterr().out


def test_the_budget_counts_only_the_current_session_so_every_day_gets_a_fresh_one(cli):
    cli("--runs", "2", "--tag", "t", "--max-tokens", "2000")                                   # day 1: 2 runs (2,000 tokens)
    (partial,) = cli.results.glob("*.partial")
    cli.seen.clear()
    cli("--resume", str(partial), "--max-tokens", "2000")                                      # day 2: a fresh 2,000, not "already 2,000 used"
    assert len(cli.seen) == 2


def test_whichever_limit_comes_first_wins(cli, capsys):
    cli("--runs", "2", "--tag", "t", "--max-tokens", "100000", "--max-runs", "1")
    assert len(cli.seen) == 1 and "as you asked (1 runs)" in capsys.readouterr().out


def test_a_zero_or_missing_budget_means_no_limit(cli):
    cli("--runs", "2", "--tag", "t", "--max-tokens", "0")
    assert len(cli.seen) == 4 and len(list(cli.results.glob("*.json"))) == 1


def test_the_api_stop_message_says_how_many_tokens_had_been_used(cli, monkeypatch, capsys):
    count = {"n": 0}

    def failing(case, run_number, work_dir, trace_dir, impl="loop", router="rules"):
        count["n"] += 1
        return {**result(case["id"], [["refunds"]]), "run": run_number, "tools": [], "new_refunds": [], "tickets": [], "traces": [],
                "final_text": "", "stop_reason": "model_error" if count["n"] > 2 else "end_turn", "passed": count["n"] <= 2}
    monkeypatch.setattr(run_evals, "run_case", failing)
    assert cli("--runs", "3", "--tag", "t") == 2                                               # 2 good runs, then 3 API failures in a row
    out = capsys.readouterr().out
    assert "STOPPED" in out and "This session had used 5,000 tokens before that" in out
