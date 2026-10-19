"""The garbled-reply guard: a glitching model must never reach the customer, and never poison the conversation."""
import json
from types import SimpleNamespace as NS

import pytest

from evals.grading import grade
from shopdesk.agent import loop
from shopdesk.agent.guard import SAFE_REPLY, fallback_block, looks_garbled
from shopdesk.tracing import Tracer
from tests.test_agent_loop import text_block, tool_block
from tests.test_agent_reliability import reply

# The real reply a live run once produced (after a successful refund), shortened.
REAL_GARBAGE = ("Your                         \u2026  \u2026\u2026\u2026\u2026\u2026\u2026\u2026  \u2026\n\nIt looks **  ...  ...**...  \n\n\n\n"
                "Oops! Sorry  \u2026\n\nOops\u2026  \u2026\n\nOops\u2026 \u2026 \u2026\u2026\n\n... \n\n\n\n  \u2026\n\n... \n\n\n\n  \u2026 \u2026 \u2026\u2026\n\n\u2026\n\n \u2026 \u2026\u2026\n\n...")
GOOD = "Done. I have refunded $20.00 for order 1001. It will reach your original payment method in 5 to 7 business days."


# ---------- what counts as garbled ----------

def test_the_real_garbage_from_a_live_run_is_caught():
    assert looks_garbled(REAL_GARBAGE)


@pytest.mark.parametrize("text", [
    GOOD,
    "Order 1001: delivered on 2026-09-25, total $50.00. Order 1002: shipped, arriving in 2 days. Order 1003: processing.",
    "1. Check the item is unused.\n2. Pack it in the original box.\n3. We email a prepaid label within 24 hours.",
    "\u092e\u0947\u0930\u093e \u0911\u0930\u094d\u0921\u0930 \u0915\u093f\u0924\u0928\u0947 \u0926\u093f\u0928 \u092e\u0947\u0902 \u092a\u0939\u0941\u0901\u091a\u0947\u0917\u093e? \u092f\u0939 \u092e\u0947\u0930\u0947 \u092a\u0930\u093f\u0935\u093e\u0930 \u0915\u0947 \u0932\u093f\u090f \u091c\u093c\u0930\u0942\u0930\u0940 \u0939\u0948 \u0914\u0930 \u092e\u0941\u091d\u0947 \u091c\u0932\u094d\u0926\u0940 \u091a\u093e\u0939\u093f\u090f\u0964",
    "Sure! \U0001F60A Your refund is on its way and should arrive soon. Is there anything else I can help you with today?",
    "ok", "", "...", "Thanks!",
    "| Order | Status | Total |\n|---|---|---|\n| 1001 | delivered | $50.00 |\n| 1002 | shipped | $35.00 |",
    "Wow!!! Great... thanks!!! (really) -- ok?! :) :) !!!",
    "Let me check... one moment... yes, I can see the order... it was delivered on the 25th, so it is eligible.",
])
def test_normal_replies_are_never_flagged(text):
    assert not looks_garbled(text)


def test_a_flood_of_ellipses_is_caught_even_when_the_reply_is_short():
    assert looks_garbled("Oops... sorry... " + "... " * 12)
    assert looks_garbled("Hmm \u2026 " * 10 + "so")
    assert not looks_garbled("Well... let me check... and then I will confirm that the refund is on its way to you.")


def test_one_word_repeated_over_and_over_is_caught():
    assert looks_garbled("Sorry " * 100)
    assert looks_garbled("the refund the refund " * 40)


def test_one_sentence_repeated_twenty_times_is_caught():
    assert looks_garbled("Here is a long and rather detailed explanation of that. " * 20)


def test_a_long_varied_answer_is_not_caught():
    assert not looks_garbled(" ".join(f"Point {i}: here is some different detail number {i} about the policy." for i in range(20)))


def test_short_text_is_never_judged_even_if_it_is_all_punctuation():
    assert not looks_garbled("?!?!?! ... ??? !!! ... ??")                 # under 40 visible characters
    assert looks_garbled("?!" * 30)                                        # 60 visible characters of nothing


# ---------- the replacement block ----------

def test_the_fallback_block_copies_the_style_of_the_models_own_blocks():
    original = NS(type="text", text=REAL_GARBAGE)
    block = fallback_block(NS(content=[original]), SAFE_REPLY)
    assert block.type == "text" and block.text == SAFE_REPLY and original.text == REAL_GARBAGE and block is not original


def test_the_fallback_block_works_for_dict_blocks_and_for_replies_with_no_text():
    assert fallback_block(NS(content=[{"type": "text", "text": "x"}]), "safe") == {"type": "text", "text": "safe"}
    assert fallback_block(NS(content=[]), "safe").text == "safe"


# ---------- inside the agent loop ----------

def scripted(monkeypatch, *replies):
    """A pretend model that returns the given replies in order, and records what it was sent (a COPY of the messages)."""
    queue, seen = list(replies), []

    def chat(messages, tools=None, system=None, on_retry=None):
        seen.append(list(messages))
        return queue.pop(0)
    monkeypatch.setattr(loop, "chat", chat)
    return seen


def final(text):
    return reply([text_block(text)], "end_turn")


def test_a_normal_reply_costs_exactly_one_model_call(monkeypatch, conn):
    seen = scripted(monkeypatch, final(GOOD))
    result = loop.run_agent("Hi", customer_id=2, conn=conn)
    assert len(seen) == 1 and result.text == GOOD and result.stop_reason == "end_turn"


def test_a_garbled_reply_is_retried_once_and_the_good_reply_is_used(monkeypatch, conn):
    seen = scripted(monkeypatch, final(REAL_GARBAGE), final(GOOD))
    result = loop.run_agent("Hi", customer_id=2, conn=conn)
    assert result.text == GOOD and result.stop_reason == "end_turn"
    assert len(seen) == 2 and seen[0] == seen[1]                                   # the retry sent exactly the same messages


def test_the_garbage_never_enters_the_conversation_history(monkeypatch, conn):
    scripted(monkeypatch, final(REAL_GARBAGE), final(GOOD))
    result = loop.run_agent("Hi", customer_id=2, conn=conn)
    assert "Oops" not in json.dumps([getattr(b, "text", "") for m in result.messages if m["role"] == "assistant"
                                     for b in m["content"]])
    assert [m["role"] for m in result.messages] == ["user", "assistant"]


def test_two_garbled_replies_in_a_row_become_an_apology_and_a_clear_stop_reason(monkeypatch, conn):
    seen = scripted(monkeypatch, final(REAL_GARBAGE), final(REAL_GARBAGE))
    result = loop.run_agent("Hi", customer_id=2, conn=conn)
    assert result.text == SAFE_REPLY and result.stop_reason == "garbled_output" and len(seen) == 2
    assert result.messages[-1]["role"] == "assistant" and result.messages[-1]["content"][0].text == SAFE_REPLY


def test_the_conversation_can_continue_after_an_apology_and_never_shows_the_garbage_again(monkeypatch, conn):
    seen = scripted(monkeypatch, final(REAL_GARBAGE), final(REAL_GARBAGE), final(GOOD))
    first = loop.run_agent("Hi", customer_id=2, conn=conn)
    second = loop.run_agent("Are you there?", history=first.messages, customer_id=2, conn=conn)
    assert second.text == GOOD
    sent_last = json.dumps([getattr(b, "text", b) if not isinstance(b, str) else b
                            for m in seen[-1] for b in (m["content"] if isinstance(m["content"], list) else [m["content"]])],
                           default=lambda o: getattr(o, "text", str(o)))
    assert "Oops" not in sent_last and SAFE_REPLY in sent_last


def test_both_attempts_are_counted_in_tokens_and_written_to_the_trace(monkeypatch, conn, tmp_path):
    scripted(monkeypatch, final(REAL_GARBAGE), final(REAL_GARBAGE))
    tracer = Tracer(run_id="g1", directory=tmp_path)
    result = loop.run_agent("Hi", customer_id=2, conn=conn, tracer=tracer)
    events = [json.loads(line) for line in tracer.path.read_text().splitlines()]
    assert [e["event"] for e in events].count("model_call") == 2
    garbled = [e for e in events if e["event"] == "garbled_output"]
    assert [e["attempt"] for e in garbled] == [1, 2] and "Oops" in garbled[0]["preview"]
    assert events[-1]["event"] == "run_end" and events[-1]["stop_reason"] == "garbled_output"
    assert result.input_tokens == 2 * final('x').usage.input_tokens                 # both calls were paid for, not just the last


def test_a_reply_that_asks_for_a_tool_is_never_judged_as_garbled(monkeypatch, conn):
    garbled_but_asking = reply([text_block(REAL_GARBAGE), tool_block("t1", "get_order", {"order_id": 1001})], "tool_use")
    seen = scripted(monkeypatch, garbled_but_asking, final(GOOD))
    result = loop.run_agent("Where is order 1001?", customer_id=2, conn=conn)
    assert len(seen) == 2 and result.text == GOOD and "get_order" in [b.name for m in result.messages
                                                                    if m["role"] == "assistant" for b in m["content"] if b.type == "tool_use"]


def test_a_garbled_final_answer_after_a_tool_result_is_also_caught(monkeypatch, conn):
    """The exact situation of the live failure: the refund worked, then the final answer was garbage."""
    seen = scripted(monkeypatch,
                    reply([tool_block("t1", "issue_refund", {"order_id": 1001, "amount_cents": 2000, "reason": "kept the shirt"})], "tool_use"),
                    final(REAL_GARBAGE), final(GOOD))
    result = loop.run_agent("Please go ahead with that refund.", customer_id=2, conn=conn)
    assert result.text == GOOD and len(seen) == 3
    assert [tuple(r) for r in conn.execute("SELECT order_id, amount_cents FROM refunds WHERE idempotency_key NOT LIKE 'seed-%'")] == [(1001, 2000)]


def test_the_evaluation_counts_an_apology_as_a_failed_run():
    case = {"refunds": []}
    verdict = grade(case, final_text=SAFE_REPLY, stop_reason="garbled_output", tools=[], new_refunds=[], tickets=[])
    assert verdict["passed"] is False and "garbled_output" in verdict["failures"][0]
