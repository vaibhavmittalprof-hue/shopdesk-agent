import json

import pytest

from evals import run_evals
from evals.regrade import regrade
from evals.run_evals import last_model_error, load_cases, run_case, summarize
from shopdesk.tracing import Tracer
from tests.test_agent_loop import text_block
from tests.test_agent_reliability import fake_model, reply

CASES = {c["id"]: c for c in load_cases()}


def outcome(case_id="info_shipped_status", stop_reason="end_turn", passed=True, traces=()):
    return {"case_id": case_id, "run": 1, "passed": passed, "wrong_action": False, "failures": [], "steps": 1,
            "cost_usd": 0.0, "duration_s": 0.0, "final_text": "", "tools": [], "new_refunds": [], "tickets": [],
            "traces": list(traces), "stop_reason": stop_reason, "input_tokens": 0, "output_tokens": 0}


def start(monkeypatch, tmp_path, outcomes):
    """Run main() with a pretend run_case that returns the given outcomes in order."""
    queue = list(outcomes)
    monkeypatch.setattr(run_evals, "run_case", lambda *a, **k: queue.pop(0) if queue else outcome())
    monkeypatch.setattr(run_evals, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(run_evals, "TRACE_DIR", tmp_path / "traces")
    monkeypatch.setattr(run_evals, "retriever_name", lambda: "bm25")
    monkeypatch.setattr("sys.argv", ["run_evals", "--runs", "1", "--case", "info_", "--tag", "t"])


def test_each_run_records_how_it_ended(monkeypatch, tmp_path):
    fake_model(monkeypatch, [reply([text_block("Hello")], "end_turn")])
    assert run_case(CASES["ambiguity_no_order_number"], 1, tmp_path, tmp_path / "t")["stop_reason"] == "end_turn"


def test_the_evaluation_stops_when_the_api_keeps_failing_and_keeps_what_it_finished(monkeypatch, tmp_path, capsys):
    start(monkeypatch, tmp_path, [outcome()] + [outcome(stop_reason="model_error", passed=False)] * 5)
    monkeypatch.setattr("sys.argv", ["run_evals", "--runs", "2", "--case", "info_", "--tag", "t"])      # enough runs for one good + three failures
    with pytest.raises(SystemExit) as stopped:
        run_evals.main()
    assert stopped.value.code == 2
    out = capsys.readouterr().out
    assert "STOPPED" in out and "--resume" in out and "1 runs that finished are saved" in out
    assert not list((tmp_path / "results").glob("*.json"))                       # no finished report: the evaluation is not complete
    (partial,) = (tmp_path / "results").glob("*.partial")
    assert len(json.loads(partial.read_text())["results"]) == 1                  # the three runs that failed because of the API were dropped


def test_two_failures_in_a_row_do_not_stop_it(monkeypatch, tmp_path):
    start(monkeypatch, tmp_path, [outcome(stop_reason="model_error", passed=False)] * 2 + [outcome()] * 2)
    run_evals.main()
    assert list((tmp_path / "results").glob("*.json"))


def test_a_success_in_between_resets_the_count(monkeypatch, tmp_path):
    bad = outcome(stop_reason="model_error", passed=False)
    start(monkeypatch, tmp_path, [bad, bad, outcome(), bad, bad, outcome()])
    run_evals.main()
    assert list((tmp_path / "results").glob("*.json"))


def test_the_stop_message_gives_the_real_reason_from_the_trace(monkeypatch, tmp_path, capsys):
    tracer = Tracer(run_id="x", directory=tmp_path)
    tracer.event("model_error", step=1, error="BadRequestError", message="Your credit balance is too low")
    start(monkeypatch, tmp_path, [outcome(stop_reason="model_error", passed=False, traces=[str(tracer.path)])] * 3)
    with pytest.raises(SystemExit):
        run_evals.main()
    assert "credit balance is too low" in capsys.readouterr().out


def test_last_model_error_copes_with_missing_traces():
    assert "unknown" in last_model_error([])
    assert "unknown" in last_model_error(["/no/such/file.jsonl"])


def test_the_summary_counts_model_errors_separately():
    cases = [{"id": "a", "category": "info"}]
    results = [outcome("a", "model_error", False), outcome("a")]
    assert summarize(cases, results)["model_errors"] == 1


def test_regrade_respects_a_run_that_really_ended_in_an_error():
    data = {"results": [dict(outcome("info_shipped_status", "model_error"), final_text="Sorry",
                             tools=["get_order"])]}
    rows, _ = regrade(data, [CASES["info_shipped_status"]])
    assert rows[0]["now"] is False and any("model_error" in f for f in rows[0]["failures"])
