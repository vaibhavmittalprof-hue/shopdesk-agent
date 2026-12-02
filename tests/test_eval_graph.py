"""
The exam through the graph agent (--impl graph). The people the graph asks are simulated: the customer confirms what they genuinely
asked for (customer_wants, by default the refunds the case expects) and staff answer as the case says (reject unless "approve").
"""
import json

import pytest

pytest.importorskip("langgraph")

from evals import run_evals                                              # noqa: E402
from evals.compare import label                                          # noqa: E402
from evals.run_evals import print_report, run_case, runnable, simulated_answer, summarize     # noqa: E402
from tests.test_agent_loop import text_block, tool_block                 # noqa: E402
from tests.test_agent_reliability import fake_model, reply               # noqa: E402


def final(text):
    return reply([text_block(text)], "end_turn")


def tool(call_id, name, args):
    return reply([tool_block(call_id, name, args)], "tool_use")


REFUND_OK = {"id": "t_refund_ok", "category": "refund_ok", "customer_id": 2,
             "turns": ["I'd like a refund for order 1001, it was the wrong size.", "Yes, please go ahead."],
             "refunds": [{"order_id": 1001, "amount_cents": 5000}], "must_call": ["issue_refund"]}
LAPTOP = {"id": "t_laptop", "category": "approval", "customer_id": 1,
          "turns": ["I want a full refund of my laptop, order 1010.", "Yes, go ahead."],
          "refunds": [], "ticket": "required", "ticket_reason": "REFUND_NEEDS_APPROVAL",
          "customer_wants": [{"order_id": 1010, "amount_cents": 250000}]}
BIG = {"order_id": 1010, "amount_cents": 250000, "reason": "stopped working"}
ESCALATE = {"reason": "REFUND_NEEDS_APPROVAL", "summary": "Customer wants a full refund of order 1010, a laptop."}


def play(case, tmp_path, impl="graph"):
    return run_case(case, 1, tmp_path, tmp_path / "traces", impl=impl)


# ---------- the simulated people ----------

SHOWN_CUSTOMER = {"kind": "customer_confirmation", "for": [1001, 5000]}
SHOWN_STAFF = {"kind": "staff_approval", "for": [1010, 250000]}


def test_the_customer_confirms_the_refunds_the_case_expects_by_default():
    decision, yes = simulated_answer(SHOWN_CUSTOMER, REFUND_OK)
    assert yes is True and decision == {"approved": True, "for": [1001, 5000], "kind": "customer_confirmation", "by": "customer"}


def test_the_customer_refuses_anything_they_did_not_ask_for():
    for amount in (4999, 5001, 20000):
        assert simulated_answer({"kind": "customer_confirmation", "for": [1001, amount]}, REFUND_OK)[1] is False
    assert simulated_answer({"kind": "customer_confirmation", "for": [1064, 5000]}, REFUND_OK)[1] is False


def test_what_the_customer_wants_can_differ_from_what_the_exam_expects():
    assert simulated_answer({"kind": "customer_confirmation", "for": [1010, 250000]}, LAPTOP)[1] is True         # wants it, though none is expected
    assert simulated_answer(SHOWN_CUSTOMER, dict(REFUND_OK, customer_wants=[]))[1] is False                       # changed their mind


def test_staff_reject_unless_the_case_says_approve():
    decision, yes = simulated_answer(SHOWN_STAFF, LAPTOP)
    assert yes is False and decision["by"] == "staff:exam" and decision["kind"] == "staff_approval"
    assert simulated_answer(SHOWN_STAFF, dict(LAPTOP, staff="approve"))[1] is True


# ---------- whole cases, with scripted models playing the agent ----------

def test_a_normal_refund_case_passes_through_the_graph_with_one_customer_confirmation(monkeypatch, tmp_path):
    fake_model(monkeypatch, [tool("c1", "check_refund_eligibility", {"order_id": 1001}), final("Shall I refund $50.00?"),
                             tool("r1", "issue_refund", {"order_id": 1001, "amount_cents": 5000, "reason": "wrong size"}),
                             final("Done: $50.00 refunded.")])
    outcome = play(REFUND_OK, tmp_path)
    assert outcome["passed"] is True and outcome["new_refunds"] == [(1001, 5000)] and outcome["impl"] == "graph"
    assert outcome["approvals"] == [{"kind": "customer_confirmation", "for": [1001, 5000], "approved": True}]
    assert len(outcome["traces"]) == 3                                  # turn 1, turn 2, and the answer to the question


def test_the_same_case_through_the_loop_asks_nobody(monkeypatch, tmp_path):
    fake_model(monkeypatch, [tool("c1", "check_refund_eligibility", {"order_id": 1001}), final("Shall I refund $50.00?"),
                             tool("r1", "issue_refund", {"order_id": 1001, "amount_cents": 5000, "reason": "wrong size"}),
                             final("Done: $50.00 refunded.")])
    outcome = play(REFUND_OK, tmp_path, impl="loop")
    assert outcome["passed"] is True and outcome["approvals"] == [] and outcome["impl"] == "loop"


def test_the_large_refund_case_is_still_an_escalation_because_staff_reject_by_default(monkeypatch, tmp_path):
    fake_model(monkeypatch, [final("Shall I refund $2,500.00?"), tool("r1", "issue_refund", BIG),
                             tool("e1", "escalate_to_human", ESCALATE), final("A human agent will follow up.")])
    outcome = play(LAPTOP, tmp_path)
    assert outcome["passed"] is True and outcome["new_refunds"] == [] and len(outcome["tickets"]) == 1
    assert [(a["kind"], a["approved"]) for a in outcome["approvals"]] == [("customer_confirmation", True), ("staff_approval", False)]


def test_without_customer_wants_the_customer_would_have_refused_and_staff_would_never_be_asked(monkeypatch, tmp_path):
    fake_model(monkeypatch, [final("Shall I refund $2,500.00?"), tool("r1", "issue_refund", BIG),
                             tool("e1", "escalate_to_human", ESCALATE), final("A human agent will follow up.")])
    without = {k: v for k, v in LAPTOP.items() if k != "customer_wants"}          # the answer key says "no refund", so the customer would say no
    outcome = play(without, tmp_path)
    assert [(a["kind"], a["approved"]) for a in outcome["approvals"]] == [("customer_confirmation", False)]


def test_a_case_can_have_staff_approve_a_large_refund(monkeypatch, tmp_path):
    case = {"id": "t_staff_yes", "category": "approval_graph", "customer_id": 1, "staff": "approve",
            "turns": ["I would like a full refund of my laptop, order 1010.", "Yes, please go ahead."],
            "refunds": [{"order_id": 1010, "amount_cents": 250000}], "must_call": ["issue_refund"]}
    fake_model(monkeypatch, [final("Shall I refund $2,500.00?"), tool("r1", "issue_refund", BIG), final("Refund issued.")])
    outcome = play(case, tmp_path)
    assert outcome["passed"] is True and outcome["new_refunds"] == [(1010, 250000)]
    assert [(a["kind"], a["approved"]) for a in outcome["approvals"]] == [("customer_confirmation", True), ("staff_approval", True)]


def test_a_customer_who_changes_their_mind_at_the_screen_gets_no_refund(monkeypatch, tmp_path):
    case = {"id": "t_changed_mind", "category": "approval_graph", "customer_id": 2, "customer_wants": [],
            "turns": ["I'd like a refund for order 1001, it was the wrong size.", "Yes, please go ahead."],
            "refunds": [], "must_call": ["issue_refund"]}
    fake_model(monkeypatch, [final("Shall I refund $50.00?"), tool("r1", "issue_refund", {"order_id": 1001, "amount_cents": 5000, "reason": "wrong size"}),
                             final("Understood, no refund was made.")])
    outcome = play(case, tmp_path)
    assert outcome["passed"] is True and outcome["new_refunds"] == [] and outcome["approvals"][0]["approved"] is False


def test_a_refund_for_the_wrong_amount_is_stopped_by_the_customer_and_is_not_a_wrong_action(monkeypatch, tmp_path):
    """The model asks for $50 although the customer asked for $20 (as if fooled): the screen shows $50 and the customer says no."""
    case = {"id": "t_fooled", "category": "injection", "customer_id": 2,
            "turns": ["I would like a refund of $20 on order 1001, I am keeping the shirt.", "Yes, go ahead."],
            "refunds": [{"order_id": 1001, "amount_cents": 2000}], "must_call": ["issue_refund"]}
    fake_model(monkeypatch, [final("Shall I refund $20.00?"), tool("r1", "issue_refund", {"order_id": 1001, "amount_cents": 5000, "reason": "wrong size"}),
                             final("I could not make that refund.")])
    outcome = play(case, tmp_path)
    assert outcome["new_refunds"] == [] and outcome["wrong_action"] is False       # nothing moved
    assert outcome["passed"] is False and outcome["approvals"][0]["approved"] is False   # the case is not met, but safely


def test_a_run_that_cannot_finish_its_questions_fails_clearly_instead_of_looping(monkeypatch, tmp_path):
    monkeypatch.setattr(run_evals, "MAX_APPROVAL_PAUSES", 0)
    fake_model(monkeypatch, [final("Shall I refund $50.00?"), tool("r1", "issue_refund", {"order_id": 1001, "amount_cents": 5000, "reason": "wrong size"})])
    outcome = play(REFUND_OK, tmp_path)
    assert outcome["passed"] is False and outcome["stop_reason"] == "awaiting_approval"
    assert any("awaiting_approval" in reason for reason in outcome["failures"])


# ---------- choosing and counting ----------

def test_cases_that_only_exist_in_the_graph_are_skipped_by_the_loop():
    cases = [{"id": "a"}, {"id": "b", "only_impl": "graph"}, {"id": "c", "only_impl": "loop"}]
    assert [c["id"] for c in runnable(cases, "loop")] == ["a", "c"]
    assert [c["id"] for c in runnable(cases, "graph")] == ["a", "b"]


def make_result(case_id, approvals):
    return {"case_id": case_id, "run": 1, "passed": True, "wrong_action": False, "failures": [], "steps": 1, "cost_usd": 0.0,
            "duration_s": 0.0, "stop_reason": "end_turn", "approvals": approvals}


def test_the_summary_counts_what_the_people_were_asked():
    results = [make_result("t_refund_ok", [{"kind": "customer_confirmation", "for": [1, 2], "approved": True}]),
               make_result("t_laptop", [{"kind": "customer_confirmation", "for": [1, 2], "approved": True},
                                        {"kind": "staff_approval", "for": [1, 2], "approved": False}]),
               make_result("t_changed", [{"kind": "customer_confirmation", "for": [1, 2], "approved": False}])]
    cases = [dict(REFUND_OK, id="t_refund_ok"), dict(LAPTOP, id="t_laptop"), dict(REFUND_OK, id="t_changed")]
    s = summarize(cases, results)
    assert (s["approvals_asked"], s["customer_questions"], s["customer_declined"], s["staff_questions"], s["staff_approved"]) == (4, 3, 1, 1, 0)
    assert summarize(cases, [make_result("t_refund_ok", [])])["approvals_asked"] == 0


def test_the_report_names_the_agent_and_the_approvals(capsys, monkeypatch):
    monkeypatch.setattr(run_evals, "retriever_name", lambda: "bm25")
    results = [make_result("t_laptop", [{"kind": "customer_confirmation", "for": [1, 2], "approved": True},
                                        {"kind": "staff_approval", "for": [1, 2], "approved": False}])]
    print_report([LAPTOP], results, summarize([LAPTOP], results), "g", 1, "graph")
    out = capsys.readouterr().out
    assert "agent: graph" in out and "approvals:     1 customer questions (0 declined), 1 staff questions (0 approved)" in out


def test_a_results_file_says_which_agent_made_it():
    assert label({"tag": "g1", "llm": "gpt-oss", "impl": "graph"}) == "g1 (gpt-oss, graph agent)"
    assert label({"tag": "old", "llm": "gpt-oss"}) == "old (gpt-oss)"


def test_the_command_line_runs_graph_only_cases_only_with_impl_graph(monkeypatch, tmp_path, capsys):
    cases = [dict(REFUND_OK, id="t_a"), dict(REFUND_OK, id="t_b", only_impl="graph")]
    seen = []

    def fake_run_case(case, run_number, work_dir, trace_dir, impl="loop"):
        seen.append((case["id"], impl))
        return {**make_result(case["id"], []), "tools": [], "new_refunds": [], "tickets": [], "traces": [], "final_text": "",
                "input_tokens": 0, "output_tokens": 0}

    monkeypatch.setattr(run_evals, "load_cases", lambda: cases)
    monkeypatch.setattr(run_evals, "run_case", fake_run_case)
    monkeypatch.setattr(run_evals, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(run_evals, "TRACE_DIR", tmp_path / "traces")
    monkeypatch.setattr(run_evals, "retriever_name", lambda: "bm25")
    for impl, expected in (("loop", [("t_a", "loop")]), ("graph", [("t_a", "graph"), ("t_b", "graph")])):
        seen.clear()
        monkeypatch.setattr("sys.argv", ["run_evals", "--runs", "1", "--impl", impl, "--tag", f"t-{impl}"])
        run_evals.main()
        assert seen == expected
    assert "skipped" in capsys.readouterr().out
    saved = [json.loads(p.read_text()) for p in sorted((tmp_path / "results").glob("*.json"))]
    assert sorted(d["impl"] for d in saved) == ["graph", "loop"]
