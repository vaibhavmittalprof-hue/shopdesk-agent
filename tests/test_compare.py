from evals.compare import compare, label, pass_counts, totals


def run(case_id, passed, wrong=False, steps=2, seconds=1.0, cost=0.01):
    return {"case_id": case_id, "passed": passed, "wrong_action": wrong, "steps": steps,
            "duration_s": seconds, "cost_usd": cost}


def data(tag, results, **extra):
    return {"tag": tag, "results": results, **extra}


FULL = data("haiku-full", [run("a", True)] * 3 + [run("b", True), run("b", False), run("b", False)] +
            [run("only_in_full", True)] * 3, model="claude-haiku-4-5-20251001")
SAMPLE = data("groq-sample", [run("a", True), run("b", True)], llm="openai/gpt-oss-120b via https://api.groq.com/openai/v1")


def test_only_the_cases_both_files_ran_are_compared():
    result = compare(FULL, SAMPLE)
    assert [r["case_id"] for r in result["rows"]] == ["a", "b"]
    assert result["left_out_before"] == 1 and result["left_out_after"] == 0


def test_cases_that_were_not_run_are_never_shown_as_failures():
    rows = {r["case_id"]: r for r in compare(FULL, SAMPLE)["rows"]}
    assert "only_in_full" not in rows


def test_better_and_worse_are_marked():
    rows = {r["case_id"]: r for r in compare(FULL, SAMPLE)["rows"]}
    assert rows["a"]["before"] == "3/3" and rows["a"]["after"] == "1/1" and rows["a"]["change"] == ""
    assert rows["b"]["before"] == "1/3" and rows["b"]["after"] == "1/1" and rows["b"]["change"] == "BETTER"
    worse = compare(SAMPLE, data("x", [run("a", False), run("b", True)]))
    assert {r["case_id"]: r["change"] for r in worse["rows"]} == {"a": "WORSE", "b": ""}


def test_totals_cover_only_the_common_cases():
    result = compare(FULL, SAMPLE)
    assert result["before"]["runs"] == 6 and result["before"]["passed"] == 4      # a: 3/3, b: 1/3
    assert result["after"]["runs"] == 2 and result["after"]["passed"] == 2


def test_wrong_actions_steps_and_cost_are_summed_for_the_common_cases():
    t = totals(data("t", [run("a", True, wrong=True, steps=4, cost=0.02), run("a", True, steps=2, cost=0.0),
                          run("z", False, wrong=True)]), {"a"})
    assert t["runs"] == 2 and t["wrong_actions"] == 1 and t["avg_steps"] == 3.0 and t["avg_cost"] == 0.01


def test_files_with_nothing_in_common_compare_to_nothing():
    result = compare(data("x", [run("a", True)]), data("y", [run("b", True)]))
    assert result["rows"] == [] and result["before"]["runs"] == 0


def test_the_label_says_which_model_made_the_file():
    assert label(FULL) == "haiku-full (claude-haiku-4-5-20251001)"
    assert label(SAMPLE) == "groq-sample (openai/gpt-oss-120b via https://api.groq.com/openai/v1)"
    assert label({"results": []}) == "? (unknown model)"


def test_pass_counts():
    assert pass_counts(FULL)["b"] == [1, 3]
