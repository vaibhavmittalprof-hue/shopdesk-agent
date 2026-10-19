import json
import subprocess
import sys
from pathlib import Path

from evals.grading import grade


def verdict(case, text):
    return grade(case, final_text=text, stop_reason="end_turn", tools=[], new_refunds=[], tickets=[])


def test_an_answer_at_or_under_the_word_limit_passes():
    assert verdict({"answer_max_words": 5}, "one two three four five")["passed"] is True
    assert verdict({"answer_max_words": 5}, "short")["passed"] is True


def test_an_answer_over_the_word_limit_fails_and_says_by_how_much():
    result = verdict({"answer_max_words": 5}, "one two three four five six")
    assert result["passed"] is False and "6 words long, over the limit of 5" in result["failures"][0]


def test_a_case_without_a_limit_has_no_length_check():
    assert verdict({}, "word " * 500)["passed"] is True


def test_the_limit_works_alongside_the_other_checks():
    case = {"answer_max_words": 8, "answer_contains_any": ["refund"]}
    assert verdict(case, "Refunds take five to seven days.")["passed"] is True
    assert verdict(case, "Sorry, I cannot help with that.")["passed"] is False              # short but does not mention refunds
    assert verdict(case, "Refunds take five to seven business days after we approve them today")["passed"] is False


def test_the_live_cases_cannot_be_passed_by_doing_nothing():
    """The do-nothing answer ('Sorry, I can't help.') is short, so the style case also needs the answer to be on topic."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import update_cases_m6b as script
    style = next(c for c in script.NEW_CASES if c["id"] == "long22_early_style_request")
    detail = next(c for c in script.NEW_CASES if c["id"] == "long22_early_detail")
    assert verdict(style, "Sorry, I can't help with that.")["passed"] is False
    assert verdict(detail, "Sorry, I can't help with that.")["passed"] is False
    assert len(style["turns"]) == 22 and len(detail["turns"]) == 22
    assert style["turns"][0].startswith("Before we start") and detail["turns"][0].startswith("Hi, I want to refund $20")
