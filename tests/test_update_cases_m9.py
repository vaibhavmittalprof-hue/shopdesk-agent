"""The script that labels the exam with the specialist each first message should reach."""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "update_cases_m9.py"
spec = importlib.util.spec_from_file_location("update_cases_m9", SCRIPT)
m9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m9)


def write(tmp_path, ids, **extra):
    (tmp_path / "evals").mkdir(exist_ok=True)
    (tmp_path / "evals" / "cases.jsonl").write_text("\n".join(json.dumps({"id": i, "turns": ["hello"], "refunds": [], **extra}) for i in ids) + "\n")


def read(tmp_path):
    return {c["id"]: c for c in (json.loads(l) for l in (tmp_path / "evals" / "cases.jsonl").read_text().splitlines() if l.strip())}


def test_the_label_lists_are_complete_and_do_not_overlap():
    groups = [m9.ORDERS, m9.POLICY, m9.REFUNDS]
    everything = [i for g in groups for i in g]
    assert len(everything) == len(set(everything)) == 51 and [len(g) for g in groups] == [13, 8, 30]
    assert set(m9.LABELS.values()) == {"orders", "policy", "refunds"}


def test_the_style_request_case_is_deliberately_left_unlabeled():
    assert "long22_early_style_request" not in m9.LABELS


def test_the_script_labels_known_cases_leaves_unknown_ones_alone_and_keeps_everything_else(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    write(tmp_path, ["info_shipped_status", "policy_refund_timing", "refund_ok_clothing", "long22_early_style_request", "some_new_case"], category="x")
    m9.main()
    cases = read(tmp_path)
    assert [cases[i].get("first_route") for i in cases] == ["orders", "policy", "refunds", None, None]
    assert all(c["turns"] == ["hello"] and c["category"] == "x" for c in cases.values())
    out = capsys.readouterr().out
    assert "Labeled 3 of 5" in out and "long22_early_style_request" in out and "some_new_case" in out
    assert (tmp_path / "evals" / "cases.jsonl.bak").exists()


def test_running_it_twice_changes_nothing_more(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write(tmp_path, ["info_shipped_status", "refund_ok_clothing"])
    m9.main()
    once = (tmp_path / "evals" / "cases.jsonl").read_text()
    m9.main()
    assert (tmp_path / "evals" / "cases.jsonl").read_text() == once


def test_a_missing_or_broken_exam_file_is_a_clear_error_and_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="was not found"):
        m9.main()
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "cases.jsonl").write_text("{not json")
    with pytest.raises(SystemExit, match="not valid JSON"):
        m9.main()
    assert (tmp_path / "evals" / "cases.jsonl").read_text() == "{not json"


# ---------- the exam-format test must accept what this script adds (it did not, once: 49 failures) ----------

def test_the_real_exam_format_test_allows_the_field_this_script_adds():
    from tests.test_eval_cases import ALLOWED_KEYS
    assert "first_route" in ALLOWED_KEYS


def test_the_script_teaches_the_format_test_the_new_field_and_keeps_its_line_endings(tmp_path):
    for newline in ("\n", "\r\n"):
        test_file = tmp_path / "test_eval_cases.py"
        test_file.write_bytes(('ALLOWED_KEYS = {"id", "category",' + newline + '                "turns"}' + newline + "x = 1" + newline).encode())
        assert "Taught" in m9.allow_first_route_in_the_format_test(test_file)
        written = test_file.read_bytes().decode()
        assert '"first_route"' in written
        assert ("\r\n" in written) == (newline == "\r\n")
        assert m9.allow_first_route_in_the_format_test(test_file) is None                      # twice changes nothing more
        assert test_file.read_bytes().decode().count("first_route") == 1


def test_a_missing_format_test_is_skipped_and_an_unrecognised_one_gets_a_clear_note(tmp_path):
    assert m9.allow_first_route_in_the_format_test(tmp_path / "nope.py") is None
    odd = tmp_path / "odd.py"
    odd.write_text("nothing to see here\n")
    assert "by hand" in m9.allow_first_route_in_the_format_test(odd) and odd.read_text() == "nothing to see here\n"


def test_main_patches_the_format_test_when_it_is_there(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    write(tmp_path, ["info_shipped_status"])
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_eval_cases.py").write_text('ALLOWED_KEYS = {"id"}\n')
    m9.main()
    assert '"first_route"' in (tmp_path / "tests" / "test_eval_cases.py").read_text() and "Taught" in capsys.readouterr().out
