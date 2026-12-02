"""The architecture table: files side by side on the cases they all ran, with a warning when the models differ."""
import json

import pytest

from evals import compare_arch
from evals.compare_arch import common_ids, render

CASES = [{"id": cid, "category": "refund_ok", "customer_id": 2, "turns": ["x"], "refunds": [], "first_route": "refunds"} for cid in ("a", "b", "c")]


def result(case_id, run, passed=True, routes=None, tokens=1000, cost=0.01):
    return {"case_id": case_id, "run": run, "passed": passed, "wrong_action": False, "failures": [], "steps": 2, "cost_usd": cost,
            "duration_s": 3.0, "stop_reason": "end_turn", "approvals": [], "routes": routes or [], "input_tokens": tokens, "output_tokens": 0}


def dataset(tag, results, impl="loop", router=None, model="haiku", **extra):
    return {"tag": tag, "impl": impl, "router": router, "model": model, "llm": model, "results": results, **extra}


LOOP = dataset("loop", [result("a", 1), result("a", 2), result("b", 1), result("b", 2, passed=False), result("c", 1), result("c", 2)])
MULTI = dataset("multi", [result("a", 1, routes=[["refunds"]]), result("a", 2, routes=[["policy"]]), result("b", 1, routes=[["refunds"]]),
                          result("b", 2, routes=[["refunds"]]), result("c", 1, routes=[["refunds"], ["refunds>orders"]], tokens=500),
                          result("c", 2, routes=[["refunds"]], tokens=500)], impl="multi", router="rules")


def test_the_table_has_one_column_per_file_and_the_key_rows():
    out = render([LOOP, MULTI], CASES)
    for text in ("COMPARISON on the 3 cases", "loop", "multi", "multi/rules", "pass rate", "WRONG ACTIONS", "tokens per run", "cost per run",
                 "hand-overs", "first-message routing", "95% interval"):
        assert text in out
    assert "83.3% (5/6)" in out and "100.0% (6/6)" in out


def test_tokens_hand_overs_and_routing_accuracy_come_from_the_right_runs():
    out = render([LOOP, MULTI], CASES)
    assert "tokens per run" in out and "1000" in out and "833" in out                      # multi: (4*1000 + 2*500) / 6
    hand_overs = next(line for line in out.splitlines() if "hand-overs" in line)
    assert hand_overs.split()[1] == "-" and hand_overs.split()[2] == "1"                   # the loop has none to report; the multi file has one
    assert "5/6" in next(line for line in out.splitlines() if "first-message routing" in line)


def test_only_the_cases_every_file_ran_are_compared():
    extra = dataset("graph", LOOP["results"] + [result("zzz", 1)], impl="graph")
    only_two = dataset("short", [result("a", 1), result("b", 1)])
    assert common_ids([LOOP, extra], {"a", "b", "c", "zzz"}) == {"a", "b", "c"}
    assert common_ids([LOOP, only_two], {"a", "b", "c"}) == {"a", "b"}
    assert "COMPARISON on the 2 cases" in render([LOOP, only_two], CASES)


def test_different_models_are_flagged_loudly():
    other = dataset("groq", LOOP["results"], model="gpt-oss-120b")
    out = render([LOOP, other], CASES)
    assert "WARNING" in out and "DIFFERENT MODELS" in out and "gpt-oss-120b" in out and "haiku" in out
    assert "WARNING" not in render([LOOP, MULTI], CASES)


def test_the_cases_where_the_files_disagree_are_listed():
    out = render([LOOP, MULTI], CASES)
    assert "CASES WHERE THE FILES DISAGREE (1)" in out
    line = next(line for line in out.splitlines() if line.strip().startswith("b "))
    assert "1/2" in line and "2/2" in line
    assert "Every case has the same pass count" in render([LOOP, dataset("same", LOOP["results"])], CASES)


def test_it_refuses_unusable_input(tmp_path, monkeypatch):
    monkeypatch.setattr(compare_arch, "load_cases", lambda: CASES)
    with pytest.raises(SystemExit, match="at least two"):
        compare_arch.main([str(tmp_path / "one.json")])
    with pytest.raises(SystemExit, match="was not found"):
        compare_arch.main([str(tmp_path / "a.json"), str(tmp_path / "b.json")])
    broken = tmp_path / "broken.json"
    broken.write_text("not json")
    good = tmp_path / "good.json"
    good.write_text(json.dumps(LOOP))
    with pytest.raises(SystemExit, match="not a results file"):
        compare_arch.main([str(good), str(broken)])
    nothing = tmp_path / "nothing.json"
    nothing.write_text(json.dumps(dataset("n", [result("other", 1)])))
    with pytest.raises(SystemExit, match="no case in common"):
        compare_arch.main([str(good), str(nothing)])


def test_main_prints_the_table_for_real_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(compare_arch, "load_cases", lambda: CASES)
    paths = []
    for name, data in (("loop.json", LOOP), ("multi.json", MULTI)):
        (tmp_path / name).write_text(json.dumps(data))
        paths.append(str(tmp_path / name))
    compare_arch.main(paths)
    assert "COMPARISON on the 3 cases" in capsys.readouterr().out
