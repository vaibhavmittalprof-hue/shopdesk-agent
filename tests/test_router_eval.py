"""The router evaluation: the held-out messages, the in-sample warning, and the model-router measurement (with a pretend model)."""
import pytest

from evals import router_eval
from evals.router_eval import accuracy, evaluate_model, evaluate_rules, exam_items, holdout_items
from evals.router_holdout import HOLDOUT
from shopdesk.agent import loop
from tests.test_agent_loop import text_block
from tests.test_agent_reliability import reply


def test_the_held_out_set_is_balanced_labeled_and_free_of_duplicates():
    labels = [want for _, want in HOLDOUT]
    assert len(HOLDOUT) == 36 and {labels.count(x) for x in ("orders", "policy", "refunds")} == {12}
    assert set(labels) == {"orders", "policy", "refunds"} and len({text for text, _ in HOLDOUT}) == 36


def test_the_rules_routers_held_out_misses_are_exactly_these_known_ones():
    """
    A change that moves this list must be a CONSCIOUS one. And if the rules are changed to fix some of these, those messages are no
    longer held out: write new ones before measuring again.
    """
    wrong = {item["text"] for item, route in evaluate_rules(holdout_items()) if route != item["expected"]}
    assert wrong == {"Can you tell me when my stuff will arrive?", "Show me everything I've bought", "Can you confirm my last purchase went through?",
                     "Is there a fee for returning items?", "Are gift cards refundable?", "I'd like to send back my headphones",
                     "Can you reverse the charge for 1001?", "I want to speak to someone about a problem with my order"}
    assert accuracy(evaluate_rules(holdout_items())) == (28, 36)


def test_only_labeled_exam_cases_are_used():
    cases = [{"id": "a", "turns": ["x", "y"], "first_route": "orders"}, {"id": "b", "turns": ["z"]}]
    assert exam_items(cases) == [{"id": "a", "text": "x", "expected": "orders"}]


# ---------- the model router ----------

def pretend_router(monkeypatch, answers, tokens=(100, 5)):
    queue = list(answers)

    def chat(messages, tools=None, system=None, on_retry=None, **kwargs):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return reply([text_block(item)], "end_turn", in_tok=tokens[0], out_tok=tokens[1])
    monkeypatch.setattr(loop, "chat", chat)


ITEMS = [{"id": f"i{n}", "text": f"message {n}", "expected": want} for n, want in enumerate(["orders", "policy", "refunds", "refunds"])]


def test_the_model_router_is_scored_and_its_tokens_counted(monkeypatch):
    pretend_router(monkeypatch, ["orders", "Policy.", "orders", "I am not sure"])
    rows, tokens, stopped = evaluate_model(ITEMS)
    assert accuracy(rows) == (2, 4) and tokens == 4 * 105 and stopped is None
    assert [route for _, route in rows] == ["orders", "policy", "orders", None]            # an unreadable answer counts as wrong, not as a crash


def test_the_model_router_stops_early_and_keeps_what_it_has_when_the_api_keeps_failing(monkeypatch):
    pretend_router(monkeypatch, ["orders", RuntimeError("429 daily limit"), RuntimeError("429 daily limit"), RuntimeError("429 daily limit")])
    rows, tokens, stopped = evaluate_model(ITEMS)
    assert len(rows) == 1 and tokens == 105 and "RuntimeError" in stopped and "429" in stopped


def test_a_success_between_failures_resets_the_count(monkeypatch):
    pretend_router(monkeypatch, [RuntimeError("x"), RuntimeError("x"), "policy", RuntimeError("x"), RuntimeError("x")])
    rows, _, stopped = evaluate_model(ITEMS)
    assert len(rows) == 1 and stopped is None


# ---------- the printed report ----------

def test_the_report_labels_the_exam_as_in_sample_and_the_held_out_set_as_the_number_to_believe(monkeypatch, capsys):
    monkeypatch.setattr(router_eval, "load_cases", lambda: [{"id": "a", "turns": ["Refund order 1001"], "first_route": "refunds"}])
    router_eval.main([])
    out = capsys.readouterr().out
    assert "IN-SAMPLE" in out and "the number to believe" in out and "rules router:  28/36 = 77.8% correct" in out
    assert "Is there a fee for returning items?" in out and "--llm" in out


def test_without_exam_labels_it_still_reports_the_held_out_set_and_says_how_to_add_the_rest(monkeypatch, capsys):
    monkeypatch.setattr(router_eval, "load_cases", lambda: [{"id": "a", "turns": ["x"]}])
    router_eval.main([])
    out = capsys.readouterr().out
    assert "update_cases_m9.py" in out and "HELD-OUT MESSAGES" in out and "THE EXAM'S FIRST MESSAGES" not in out


def test_with_llm_both_routers_are_shown_side_by_side(monkeypatch, capsys):
    monkeypatch.setattr(router_eval, "load_cases", lambda: [])
    pretend_router(monkeypatch, [want for _, want in HOLDOUT])                                  # a model that gets every one right
    router_eval.main(["--llm"])
    out = capsys.readouterr().out
    assert "model router:  36/36 = 100.0% correct" in out and "tokens used" in out and "rules router:  28/36" in out
