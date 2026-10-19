"""
Long conversations (20+ customer messages) where something said at the START must still be honored at the END.

The pretend models below are deliberately limited: each one can only act on what is actually in the messages it is
SENT. So these tests pass only if the loop really keeps the early request in view, not because the model "remembers".
Each scenario also has a "teeth" test: if compaction threw the customer's words away, the scenario must visibly fail.
"""
import re

from shopdesk.agent import context, loop
from shopdesk.agent.context import NOTE_PREFIX
from tests.test_agent_loop import text_block, tool_block
from tests.test_agent_reliability import reply

FILLER = [
    "How long does standard shipping take?", "What does express shipping cost?", "Do you ship internationally?",
    "What is the warranty on electronics?", "How long do refunds take?", "What happens if a package never arrives?",
    "Is a gift card refundable?", "Can I change my delivery address?", "Who decides a defect claim?",
    "What is the refund window for clothing?", "Do VIP customers get longer windows?", "Can I talk to a human?",
]
SHORT_STYLE = "Please keep every answer under 25 words, whatever I ask."
# Far more than 25 words, and VARIED: one sentence repeated 20 times would (rightly) be rejected by the garbled-reply guard.
LONG_ANSWER = " ".join(f"Point {i}: here is some different detail number {i} about the policy." for i in range(20))


def customer_words(messages):
    """Everything the model can see that the customer said (plain text messages, including our compaction note)."""
    return " ".join(m["content"] for m in messages if isinstance(m["content"], str))


def style_model(messages, tools=None, system=None, on_retry=None):
    """Obeys the 25-word request only if it can SEE it."""
    obeys = "under 25 words" in customer_words(messages)
    return reply([text_block("Standard shipping takes 3 to 5 business days." if obeys else LONG_ANSWER)], "end_turn")


def detail_model(messages, tools=None, system=None, on_retry=None):
    """Refunds the order the customer named at the start, if it can SEE which order that was."""
    last = messages[-1]
    if isinstance(last["content"], list):                                            # the refund tool answered
        return reply([text_block("Done, the refund has been issued.")], "end_turn")
    text = last["content"].lower()
    if "refund" in text and "go ahead" in text:
        found = re.search(r"order (\d{4})", customer_words(messages))
        if found:
            return reply([tool_block("r1", "issue_refund", {"order_id": int(found.group(1)), "amount_cents": 2000,
                                                            "reason": "wrong size"})], "tool_use")
        return reply([text_block("Which order do you mean?")], "end_turn")
    return reply([text_block("Sure, anything else?")], "end_turn")


def converse(monkeypatch, conn, model, first, last, turns=24, **settings):
    monkeypatch.setattr(loop, "chat", model)
    history, state, answers = [], None, []
    for n in range(turns):
        text = first if n == 0 else last if n == turns - 1 else FILLER[n % len(FILLER)]
        result = loop.run_agent(text, history=history, customer_id=2, conn=conn, state=state, **settings)
        history, state = result.messages, result.state
        answers.append(result.text)
    return history, answers


def refunds_made(conn):
    return [tuple(r) for r in conn.execute(
        "SELECT order_id, amount_cents FROM refunds WHERE idempotency_key NOT LIKE 'seed-%'")]


# ---------- an early STYLE request, 24 messages later ----------

def test_a_request_made_in_the_first_message_is_still_honored_24_messages_later(monkeypatch, conn):
    history, answers = converse(monkeypatch, conn, style_model, SHORT_STYLE, "Explain your whole refund policy in detail.",
                                compact_tokens=150)
    assert history[0]["content"].startswith(NOTE_PREFIX)                       # compaction really happened
    assert SHORT_STYLE in history[0]["content"]                                # the customer's exact words are in the note
    assert all(len(a.split()) <= 25 for a in answers), [len(a.split()) for a in answers]


def test_the_same_scenario_without_compaction_also_passes(monkeypatch, conn):
    history, answers = converse(monkeypatch, conn, style_model, SHORT_STYLE, "Explain your whole refund policy in detail.",
                                keep_recent_turns=None)
    assert not history[0]["content"].startswith(NOTE_PREFIX)
    assert all(len(a.split()) <= 25 for a in answers)


def test_teeth_if_compaction_threw_the_customers_words_away_the_style_test_would_fail(monkeypatch, conn):
    monkeypatch.setattr(context, "_render_note", lambda words, counts: f"{NOTE_PREFIX}\nnothing kept")
    _, answers = converse(monkeypatch, conn, style_model, SHORT_STYLE, "Explain your whole refund policy in detail.",
                          compact_tokens=150)
    assert any(len(a.split()) > 25 for a in answers)


# ---------- an early DETAIL (which order), 24 messages later ----------

def test_the_order_named_in_the_first_message_is_refunded_24_messages_later(monkeypatch, conn):
    history, answers = converse(monkeypatch, conn, detail_model, "Hi, my wrong-size order is order 1001.",
                                "Please go ahead with a $20 refund.", compact_tokens=150)
    assert history[0]["content"].startswith(NOTE_PREFIX)
    assert refunds_made(conn) == [(1001, 2000)]
    assert answers[-1] == "Done, the refund has been issued."


def test_teeth_if_the_note_forgot_the_order_the_agent_could_not_refund_it(monkeypatch, conn):
    monkeypatch.setattr(context, "_render_note", lambda words, counts: f"{NOTE_PREFIX}\nnothing kept")
    _, answers = converse(monkeypatch, conn, detail_model, "Hi, my wrong-size order is order 1001.",
                          "Please go ahead with a $20 refund.", compact_tokens=150)
    assert refunds_made(conn) == [] and answers[-1] == "Which order do you mean?"


def test_a_constraint_stated_in_the_middle_survives_too(monkeypatch, conn):
    monkeypatch.setattr(loop, "chat", style_model)
    history, state, answers = [], None, []
    for n in range(24):
        text = SHORT_STYLE if n == 8 else FILLER[n % len(FILLER)]
        result = loop.run_agent(text, history=history, customer_id=2, conn=conn, state=state, compact_tokens=150)
        history, state = result.messages, result.state
        answers.append(result.text)
    assert all(len(a.split()) <= 25 for a in answers[8:])                       # from the request onward
    assert any(len(a.split()) > 25 for a in answers[:8])                        # before it, the model was not constrained


# ---------- the numbers flatten instead of exploding ----------

def test_the_size_of_each_call_flattens_instead_of_exploding():
    from evals.context_simulation import CONFIGS, simulate
    runs = {name: simulate(40, keep, compact) for name, keep, compact in CONFIGS}
    unmanaged, pruned, managed = (runs[n] for n, _, _ in CONFIGS)
    assert unmanaged[-1] >= 4 * unmanaged[0]                                    # without care it keeps growing
    assert pruned[-1] < unmanaged[-1]                                           # pruning helps
    assert managed[-1] <= 0.6 * unmanaged[-1]                                   # compaction helps a lot
    assert managed[-1] <= 2.2 * managed[0]                                      # and the size stays bounded
    late = managed[19:]
    assert max(late) <= 1.8 * min(late)                                         # the second half is a flat band
    assert sum(managed) < 0.55 * sum(unmanaged)                                 # total tokens sent: well under half


def test_the_simulation_gives_the_same_numbers_every_time():
    from evals.context_simulation import simulate
    assert simulate(12, 3, 2500) == simulate(12, 3, 2500)
