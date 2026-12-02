"""
An evaluation that is cut short (a rate limit, no credit, Ctrl+C) keeps every finished run, and --resume continues exactly where it
stopped, with the same settings and the same model, without repeating what is done.
"""
import json

import pytest

from evals import run_evals

BASE = {"category": "info", "customer_id": 2, "turns": ["Hi"], "refunds": []}
CASES = [dict(BASE, id="case_a"), dict(BASE, id="case_b"), dict(BASE, id="case_c")]       # x 2 runs = 6 runs in all


def outcome(case, run, stop_reason="end_turn"):
    return {"case_id": case["id"], "run": run, "passed": stop_reason == "end_turn", "wrong_action": False, "failures": [], "steps": 1,
            "cost_usd": 0.0, "duration_s": 0.0, "final_text": "", "tools": [], "new_refunds": [], "tickets": [], "traces": [],
            "stop_reason": stop_reason, "input_tokens": 10, "output_tokens": 5, "impl": "loop", "approvals": []}


class Fake:
    """A pretend run_case. `plan` says what happens on the Nth call (1-based): 'error' = an API failure, 'interrupt' = Ctrl+C."""

    def __init__(self, plan=None):
        self.plan, self.calls = plan or {}, []

    def __call__(self, case, run_number, work_dir, trace_dir, impl="loop"):
        self.calls.append((case["id"], run_number))
        what = self.plan.get(len(self.calls))
        if what == "interrupt":
            raise KeyboardInterrupt
        return outcome(case, run_number, "model_error" if what == "error" else "end_turn")


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.setattr(run_evals, "load_cases", lambda: CASES)
    monkeypatch.setattr(run_evals, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(run_evals, "TRACE_DIR", tmp_path / "traces")
    monkeypatch.setattr(run_evals, "retriever_name", lambda: "bm25")

    def go(fake, *args):
        monkeypatch.setattr(run_evals, "run_case", fake)
        monkeypatch.setattr("sys.argv", ["run_evals", *args])
        try:
            run_evals.main()
            return 0
        except SystemExit as exc:
            return exc.code
    go.results = tmp_path / "results"
    return go


def partial_of(setup):
    (path,) = setup.results.glob("*.partial")
    return path, json.loads(path.read_text())


# ---------- saving as it goes ----------

def test_a_complete_evaluation_leaves_a_report_and_no_partial_file(setup):
    assert setup(Fake(), "--runs", "2", "--tag", "t") == 0
    assert len(list(setup.results.glob("*.json"))) == 1 and not list(setup.results.glob("*.partial"))


def test_the_finished_runs_are_saved_after_every_run(setup):
    seen = []

    class Watching(Fake):
        def __call__(self, case, run_number, *a, **k):
            seen.append(len(json.loads(next(setup.results.glob("*.partial")).read_text())["results"]) if list(setup.results.glob("*.partial")) else 0)
            return super().__call__(case, run_number, *a, **k)
    setup(Watching(), "--runs", "2", "--tag", "t")
    assert seen == [0, 1, 2, 3, 4, 5]                      # before each run, everything before it was already on disk


def test_ctrl_c_keeps_what_finished_and_says_how_to_continue(setup, capsys):
    assert setup(Fake({3: "interrupt"}), "--runs", "2", "--tag", "t") == 130
    out = capsys.readouterr().out
    path, data = partial_of(setup)
    assert len(data["results"]) == 2 and "Interrupted" in out and f"--resume {path}" in out
    assert data["header"]["tag"] == "t" and data["header"]["runs_per_case"] == 2 and data["header"]["impl"] == "loop"


def test_an_api_stop_keeps_the_finished_runs_drops_the_three_failed_ones_and_explains(setup, capsys):
    fake = Fake({4: "error", 5: "error", 6: "error"})              # three failures in a row after three good runs
    assert setup(fake, "--runs", "2", "--tag", "t") == 2
    out = capsys.readouterr().out
    path, data = partial_of(setup)
    assert [(r["case_id"], r["run"]) for r in data["results"]] == [("case_a", 1), ("case_a", 2), ("case_b", 1)]
    assert "STOPPED" in out and "daily limit" in out and f"--resume {path}" in out and not list(setup.results.glob("*.json"))


def test_a_single_api_failure_in_the_middle_is_kept_as_a_result_not_dropped(setup):
    setup(Fake({2: "error"}), "--runs", "2", "--tag", "t")
    (report,) = setup.results.glob("*.json")
    results = json.loads(report.read_text())["results"]
    assert len(results) == 6 and [r["stop_reason"] for r in results].count("model_error") == 1


# ---------- resuming ----------

def test_resume_runs_only_what_is_missing_and_finishes_the_report(setup, capsys):
    setup(Fake({4: "error", 5: "error", 6: "error"}), "--runs", "2", "--tag", "t")
    path, _ = partial_of(setup)
    again = Fake()
    assert setup(again, "--resume", str(path)) == 0
    assert again.calls == [("case_b", 2), ("case_c", 1), ("case_c", 2)]       # the three runs that failed because of the API are redone
    (report,) = setup.results.glob("*.json")
    data = json.loads(report.read_text())
    assert data["tag"] == "t" and len(data["results"]) == 6 and not list(setup.results.glob("*.partial"))
    assert "Resuming 't': 3 runs are already done" in capsys.readouterr().out


def test_an_interrupted_and_resumed_evaluation_gives_the_same_report_as_an_uninterrupted_one(setup):
    setup(Fake(), "--runs", "2", "--tag", "straight")
    setup(Fake({4: "interrupt"}), "--runs", "2", "--tag", "cut")
    path, _ = partial_of(setup)
    setup(Fake(), "--resume", str(path))
    straight = json.loads(next(setup.results.glob("*straight.json")).read_text())
    cut = json.loads(next(setup.results.glob("*cut.json")).read_text())
    assert straight["summary"] == cut["summary"]
    assert sorted((r["case_id"], r["run"]) for r in straight["results"]) == sorted((r["case_id"], r["run"]) for r in cut["results"])


def test_the_settings_come_from_the_partial_file_not_from_the_command_line(setup):
    setup(Fake({3: "interrupt"}), "--runs", "2", "--tag", "original", "--case", "case_")
    path, _ = partial_of(setup)
    again = Fake()
    setup(again, "--resume", str(path), "--runs", "9", "--tag", "ignored")
    (report,) = setup.results.glob("*.json")
    data = json.loads(report.read_text())
    assert data["tag"] == "original" and data["runs_per_case"] == 2 and len(data["results"]) == 6


def test_resume_refuses_to_mix_two_models_and_runs_nothing(setup, monkeypatch):
    setup(Fake({3: "interrupt"}), "--runs", "2", "--tag", "t")
    path, _ = partial_of(setup)
    monkeypatch.setattr(run_evals, "describe", lambda: "some-other-model via elsewhere")
    again = Fake()
    code = setup(again, "--resume", str(path))
    assert isinstance(code, str) and "mix two models" in code and "some-other-model" in code and again.calls == []


def test_resume_with_a_missing_or_unreadable_file_is_a_clear_error(setup, tmp_path):
    assert "was not found" in setup(Fake(), "--resume", str(tmp_path / "nope.partial"))
    broken = tmp_path / "broken.partial"
    broken.write_text("this is not json")
    assert "cannot be read" in setup(Fake(), "--resume", str(broken))


def test_resuming_an_evaluation_that_already_finished_every_run_just_builds_the_report(setup):
    setup(Fake({4: "interrupt"}), "--runs", "2", "--tag", "t")
    path, data = partial_of(setup)
    data["results"] = [outcome(case, run) for case in CASES for run in (1, 2)]               # pretend nothing is missing
    path.write_text(json.dumps(data))
    again = Fake()
    assert setup(again, "--resume", str(path)) == 0 and again.calls == [] and len(list(setup.results.glob("*.json"))) == 1


def test_partial_files_do_not_look_like_results_files(setup):
    setup(Fake({3: "interrupt"}), "--runs", "2", "--tag", "t")
    assert not list(setup.results.glob("*.json")) and len(list(setup.results.glob("*.partial"))) == 1
