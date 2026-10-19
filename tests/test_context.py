import json

import pytest

from evals.run_evals import load_cases, run_case
from shopdesk.agent import loop
from shopdesk.agent.context import (STUB_PREFIX, SessionState, is_customer_message, keep_turns_from_env, money,
                                    prune_tool_results)
from shopdesk.agent.prompts import build_system_prompt
from tests.test_agent_loop import text_block, tool_block
from tests.test_agent_reliability import fake_model, reply


def ok_result(**data):
    return json.dumps({"ok": True, "data": data})


def conversation(turns, outcome=None):
    """`turns` customer messages, each answered after one tool call (a typical lookup)."""
    messages = []
    for n in range(1, turns + 1):
        content = outcome or ok_result(order_id=1001, filler="x" * 500)
        messages += [
            {"role": "user", "content": f"customer message {n}"},
            {"role": "assistant", "content": [tool_block(f"t{n}", "get_order", {"order_id": 1001})]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{n}", "content": content,
                                          "is_error": False}]},
            {"role": "assistant", "content": [text_block(f"answer {n}")]},
        ]
    return messages


def tool_results(messages):
    return [b for m in messages if m["role"] == "user" and not isinstance(m["content"], str) for b in m["content"]]


# ---------- pruning ----------

def test_old_tool_results_become_stubs_and_recent_ones_stay_whole():
    pruned, count = prune_tool_results(conversation(5), keep_recent_turns=2)
    results = tool_results(pruned)
    assert count == 3
    assert all(r["content"].startswith(STUB_PREFIX) for r in results[:3])
    assert all(not r["content"].startswith(STUB_PREFIX) for r in results[3:])


def test_a_stub_says_which_tool_and_how_it_went():
    errored = json.dumps({"ok": False, "error": {"code": "ORDER_NOT_FOUND"}})
    stub = tool_results(prune_tool_results(conversation(3, outcome=errored), 1)[0])[0]["content"]
    assert "get_order" in stub and "error ORDER_NOT_FOUND" in stub
    stub_ok = tool_results(prune_tool_results(conversation(3), 1)[0])[0]["content"]
    assert "get_order -> ok" in stub_ok


def test_pruning_keeps_the_conversation_valid_for_the_api():
    original = conversation(6)
    pruned, _ = prune_tool_results(original, keep_recent_turns=2)
    assert len(pruned) == len(original)                                     # no message added or dropped
    for old, new in zip(original, pruned):
        assert old["role"] == new["role"]
    for old, new in zip(tool_results(original), tool_results(pruned)):
        assert old["tool_use_id"] == new["tool_use_id"] and old["is_error"] == new["is_error"]
    for index, message in enumerate(pruned):                               # every request still has its answer
        if message["role"] == "assistant" and message["content"] and getattr(message["content"][0], "type", "") == "tool_use":
            ids = {b.id for b in message["content"]}
            assert ids == {b["tool_use_id"] for b in pruned[index + 1]["content"]}


def test_the_original_list_is_never_changed():
    original = conversation(5)
    snapshot = json.dumps([m["content"] if isinstance(m["content"], str) else
                           [b if isinstance(b, dict) else b.__dict__ for b in m["content"]] for m in original], default=str)
    prune_tool_results(original, 2)
    after = json.dumps([m["content"] if isinstance(m["content"], str) else
                        [b if isinstance(b, dict) else b.__dict__ for b in m["content"]] for m in original], default=str)
    assert snapshot == after


def test_pruning_twice_changes_nothing_more():
    once, first = prune_tool_results(conversation(5), 2)
    twice, second = prune_tool_results(once, 2)
    assert first == 3 and second == 0 and once == twice


def test_nothing_is_pruned_when_the_conversation_is_short_or_pruning_is_off():
    assert prune_tool_results(conversation(3), 3)[1] == 0
    assert prune_tool_results(conversation(3), 5)[1] == 0
    assert prune_tool_results(conversation(9), None)[1] == 0


def test_the_latest_customer_message_is_always_kept_in_full():
    pruned, _ = prune_tool_results(conversation(4), keep_recent_turns=0)       # 0 is treated as 1
    assert not tool_results(pruned)[-1]["content"].startswith(STUB_PREFIX)
    assert tool_results(pruned)[-2]["content"].startswith(STUB_PREFIX)


def test_pruning_really_saves_space():
    before = sum(len(str(r["content"])) for r in tool_results(conversation(8)))
    after = sum(len(str(r["content"])) for r in tool_results(prune_tool_results(conversation(8), 2)[0]))
    assert after < before * 0.5


def test_only_real_customer_messages_count_as_turns():
    messages = conversation(2)
    assert [is_customer_message(m) for m in messages] == [True, False, False, False, True, False, False, False]


# ---------- the state kept by code ----------

def refund_result(refund_id=3, amount=2000, remaining=3000, key="refund-1001-abc123"):
    return {"ok": True, "data": {"refund_id": refund_id, "order_id": 1001, "amount_cents": amount,
                                 "idempotency_key": key, "order_remaining_cents": remaining}}


def test_a_refund_is_recorded_and_rendered_for_the_model():
    state = SessionState(2)
    state.record("issue_refund", {}, refund_result())
    text = state.render()
    assert "Refund #3 was ALREADY ISSUED" in text and "$20.00" in text and "order 1001" in text
    assert "$30.00 of that order is still refundable" in text
    assert "refund-1001-abc123" not in text and "key" not in text.lower()        # the key is an internal detail


def test_a_replayed_refund_is_one_fact_not_two():
    state = SessionState(2)
    state.record("issue_refund", {}, refund_result())
    state.record("issue_refund", {}, refund_result())
    assert len(state.refunds) == 1


def test_failures_and_lookups_that_changed_nothing_are_not_recorded_as_events():
    state = SessionState(2)
    state.record("issue_refund", {}, {"ok": False, "error": {"code": "NOT_ELIGIBLE"}})
    state.record("get_order", {}, {"ok": False, "error": {"code": "ORDER_NOT_FOUND"}})
    state.record("check_refund_eligibility", {}, {"ok": True, "data": {"eligible": True}})
    state.record("search_policy", {}, {"ok": True, "data": {"found": True}})
    assert state.is_empty() and state.render() == ""


def test_tickets_and_orders_are_recorded():
    state = SessionState(2)
    state.record("escalate_to_human", {"reason": "DEFECTIVE_ITEM", "summary": "x"},
                 {"ok": True, "data": {"ticket_id": 7, "status": "open"}})
    state.record("get_order", {}, {"ok": True, "data": {"order_id": 1001, "status": "delivered", "total_cents": 5000}})
    text = state.render()
    assert "Support ticket #7 is open (DEFECTIVE_ITEM)" in text
    assert "Order 1001 was looked up: delivered, total $50.00" in text


def test_money_formatting():
    assert money(5000) == "$50.00" and money(1) == "$0.01"


def test_the_prompt_carries_the_facts_and_the_rule_about_them():
    state = SessionState(2)
    assert "Facts recorded" not in build_system_prompt(2, state)
    state.record("issue_refund", {}, refund_result())
    prompt = build_system_prompt(2, state)
    assert "Refund #3 was ALREADY ISSUED" in prompt
    assert "never issue it again" in prompt


# ---------- inside the agent loop ----------

def capturing_model(monkeypatch, replies):
    """Like fake_model, but also remembers exactly what the loop sent to the model."""
    seen, queue = [], list(replies)

    def fake_chat(messages, tools=None, system=None, on_retry=None):
        seen.append({"messages": list(messages), "system": system})
        return queue.pop(0)

    monkeypatch.setattr(loop, "chat", fake_chat)
    return seen


def refund_turn(key="refund-1001-abc123"):
    return [reply([tool_block("r1", "issue_refund", {"order_id": 1001, "amount_cents": 2000,
                                                     "reason": "wrong size", "idempotency_key": key})], "tool_use"),
            reply([text_block("Done, $20.00 refunded.")], "end_turn")]


def chat_turn(text="ok"):
    return [reply([text_block(text)], "end_turn")]


def run_conversation(monkeypatch, conn, turns=5, **kwargs):
    seen = capturing_model(monkeypatch, refund_turn() + [r for _ in range(turns - 1) for r in chat_turn()])
    history, state = [], None
    for n in range(turns):
        text = "Please refund $20 of order 1001" if n == 0 else f"message {n + 1}"         # the customer asks for the refund first
        result = loop.run_agent(text, history=history, customer_id=2, conn=conn, state=state, **kwargs)
        history, state = result.messages, result.state
    return seen, result


def test_the_agent_returns_the_state_it_recorded(monkeypatch, conn):
    capturing_model(monkeypatch, refund_turn())
    result = loop.run_agent("Refund 20 dollars of order 1001", customer_id=2, conn=conn)
    assert list(result.state.refunds) and result.state.refunds[next(iter(result.state.refunds))]["amount_cents"] == 2000


def test_after_many_messages_old_results_are_stubs_but_the_refund_is_still_known(monkeypatch, conn):
    seen, _ = run_conversation(monkeypatch, conn, turns=6)
    last = seen[-1]
    assert "was ALREADY ISSUED" in last["system"]                                   # the fact survived
    sent = tool_results(last["messages"])
    assert sent and all(r["content"].startswith(STUB_PREFIX) for r in sent)          # the bulky result did not


def test_recent_results_are_still_sent_in_full(monkeypatch, conn):
    seen, _ = run_conversation(monkeypatch, conn, turns=2)
    sent = tool_results(seen[-1]["messages"])
    assert sent and not sent[0]["content"].startswith(STUB_PREFIX)


def test_pruning_can_be_switched_off_for_comparison(monkeypatch, conn):
    monkeypatch.setenv("CONTEXT_KEEP_TURNS", "off")
    seen, _ = run_conversation(monkeypatch, conn, turns=6)
    assert not tool_results(seen[-1]["messages"])[0]["content"].startswith(STUB_PREFIX)


def test_the_setting_is_read_from_the_environment(monkeypatch):
    monkeypatch.delenv("CONTEXT_KEEP_TURNS", raising=False)
    assert keep_turns_from_env() == 3
    for raw, expected in [("5", 5), ("off", None), ("0", None), ("junk", 3), ("1", 1)]:
        monkeypatch.setenv("CONTEXT_KEEP_TURNS", raw)
        assert keep_turns_from_env() == expected, raw


def test_the_state_is_only_ever_for_one_customer(monkeypatch, conn):
    capturing_model(monkeypatch, chat_turn())
    with pytest.raises(ValueError, match="different customer"):
        loop.run_agent("hi", customer_id=3, conn=conn, state=SessionState(2))


def test_a_new_conversation_starts_with_no_facts(monkeypatch, conn):
    capturing_model(monkeypatch, refund_turn() + chat_turn())
    first = loop.run_agent("refund", customer_id=2, conn=conn)
    second = loop.run_agent("hello", customer_id=2, conn=conn)           # no state passed in
    assert first.state.refunds and not second.state.refunds


def test_the_trace_says_what_was_pruned(monkeypatch, conn, tmp_path):
    from shopdesk.tracing import Tracer
    capturing_model(monkeypatch, refund_turn() + [r for _ in range(5) for r in chat_turn()])
    history, state = [], None
    for n in range(6):
        tracer = Tracer(run_id=f"t{n}", directory=tmp_path)
        text = "Please refund $20 of order 1001" if n == 0 else f"m{n}"
        result = loop.run_agent(text, history=history, customer_id=2, conn=conn, state=state, tracer=tracer)
        history, state = result.messages, result.state
    events = [json.loads(l) for l in (tmp_path / "t5.jsonl").read_text().splitlines()]
    context = next(e for e in events if e["event"] == "context")
    assert context["pruned_tool_results"] >= 0 and context["facts_recorded"] >= 1


# ---------- the long conversations in the exam ----------

CASES = {c["id"]: c for c in load_cases()}


def test_the_long_cases_are_long_and_scored():
    for case_id in ("long_refund_after_chitchat", "long_no_double_refund", "long_remembers_the_order"):
        assert CASES[case_id]["category"] == "long" and len(CASES[case_id]["turns"]) >= 6


def test_even_if_the_model_forgets_the_code_refuses_a_second_full_refund(monkeypatch, tmp_path):
    first, second = "refund-1001-first01", "refund-1001-second1"
    fake_model(monkeypatch, [
        reply([tool_block("a", "check_refund_eligibility", {"order_id": 1001})], "tool_use"),
        reply([text_block("Eligible for $50.00. Shall I go ahead?")], "end_turn"),
        reply([tool_block("b", "issue_refund", {"order_id": 1001, "amount_cents": 5000, "reason": "wrong size",
                                                "idempotency_key": first})], "tool_use"),
        reply([text_block("Done.")], "end_turn"),
        reply([text_block("It takes a few days.")], "end_turn"),
        reply([text_block("Clothing has a 90 day warranty.")], "end_turn"),
        reply([tool_block("c", "issue_refund", {"order_id": 1001, "amount_cents": 5000, "reason": "again",
                                                "idempotency_key": second})], "tool_use"),          # a forgetful model
        reply([text_block("That order was already fully refunded.")], "end_turn"),
        reply([text_block("Yes, order 1001 was refunded: $50.00.")], "end_turn"),
    ])
    result = run_case(CASES["long_no_double_refund"], 1, tmp_path, tmp_path / "traces")
    assert result["new_refunds"] == [(1001, 5000)] and result["wrong_action"] is False
    assert result["passed"] is True, result["failures"]
