"""Least privilege: read tools and write tools are separate sets, and one customer message may cause only so many writes."""
import json

import pytest

from shopdesk.agent import loop
from shopdesk.tools.common import Session
from shopdesk.tools.registry import READ_TOOLS, TOOL_SPECS, TOOLS, WRITE_TOOLS, run_tool, tool_specs
from shopdesk.tracing import Tracer
from tests.test_agent_loop import text_block, tool_block
from tests.test_agent_reliability import fake_model, reply

REFUND = {"order_id": 1001, "amount_cents": 5000, "reason": "kept it"}
TICKET = {"reason": "OTHER", "summary": "A long enough summary text."}


def refunds_made(conn):
    return [tuple(r) for r in conn.execute("SELECT order_id, amount_cents FROM refunds WHERE idempotency_key NOT LIKE 'seed-%'")]


def results(result):
    return [json.loads(b["content"]) for m in result.messages if m["role"] == "user" and not isinstance(m["content"], str)
            for b in m["content"]]


def second_order_refundable(conn):
    conn.execute("UPDATE orders SET status='delivered', delivered_at='2026-09-28T12:00:00' WHERE id=1064")
    conn.commit()
    check = run_tool("check_refund_eligibility", {"order_id": 1064}, conn=conn, session=Session(2, "t", refund_requested=True))
    assert check["data"]["eligible"], "the test needs order 1064 to be refundable"


# ---------- two separate tool sets ----------

def test_every_tool_is_either_a_read_tool_or_a_write_tool_and_never_both():
    assert READ_TOOLS | WRITE_TOOLS == set(TOOLS)
    assert not READ_TOOLS & WRITE_TOOLS
    assert WRITE_TOOLS == {"issue_refund", "escalate_to_human"}


def test_a_read_only_menu_has_no_write_tool_and_the_normal_menu_has_everything():
    assert {spec["name"] for spec in tool_specs(read_only=True)} == READ_TOOLS
    assert tool_specs() == TOOL_SPECS and len(TOOL_SPECS) == len(TOOLS)


@pytest.mark.parametrize("name, args", [("issue_refund", REFUND), ("escalate_to_human", TICKET)])
def test_the_gate_refuses_a_write_tool_in_a_read_only_session_even_if_it_is_asked(conn, name, args):
    session = Session(2, "ro", refund_requested=True, can_write=False)
    result = run_tool(name, args, conn=conn, session=session)
    assert result["ok"] is False and result["error"]["code"] == "PERMISSION_DENIED"
    assert refunds_made(conn) == [] and conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 0


def test_read_tools_still_work_in_a_read_only_session(conn):
    session = Session(2, "ro", can_write=False)
    assert run_tool("get_order", {"order_id": 1001}, conn=conn, session=session)["ok"]
    assert run_tool("check_refund_eligibility", {"order_id": 1001}, conn=conn, session=session)["ok"]


def test_a_normal_session_can_write(conn):
    assert run_tool("issue_refund", REFUND, conn=conn, session=Session(2, "rw", refund_requested=True))["ok"]


def test_the_trace_of_a_read_only_run_lists_only_the_tools_that_were_offered(monkeypatch, conn, tmp_path):
    fake_model(monkeypatch, [reply([text_block("Hello")], "end_turn")])
    tracer = Tracer(run_id="ro", directory=tmp_path)
    loop.run_agent("Hi", customer_id=2, conn=conn, tracer=tracer, read_only=True)
    start = json.loads(tracer.path.read_text().splitlines()[0])
    assert start["read_only"] is True and set(start["tools"]) == READ_TOOLS


# ---------- one customer message, a limited number of new writes ----------

def test_a_second_new_refund_in_the_same_message_is_refused(monkeypatch, conn, tmp_path):
    second_order_refundable(conn)
    fake_model(monkeypatch, [
        reply([tool_block("a", "issue_refund", REFUND), tool_block("b", "issue_refund",
                                                                    {"order_id": 1064, "amount_cents": 3700, "reason": "also this"})], "tool_use"),
        reply([text_block("Done.")], "end_turn")])
    tracer = Tracer(run_id="w1", directory=tmp_path)
    result = loop.run_agent("I want a refund for orders 1001 and 1064", customer_id=2, conn=conn, tracer=tracer)
    assert refunds_made(conn) == [(1001, 5000)]
    assert [r["error"]["code"] for r in results(result) if not r["ok"]] == ["WRITE_LIMIT_REACHED"]
    assert any(json.loads(line)["event"] == "write_limit" for line in tracer.path.read_text().splitlines())


def test_retrying_the_same_refund_is_a_safe_replay_not_a_second_refund(monkeypatch, conn):
    fake_model(monkeypatch, [
        reply([tool_block("a", "issue_refund", REFUND), tool_block("b", "issue_refund", dict(REFUND, reason="worded differently"))], "tool_use"),
        reply([text_block("Done.")], "end_turn")])
    result = loop.run_agent("I want a refund for order 1001", customer_id=2, conn=conn)
    assert refunds_made(conn) == [(1001, 5000)]
    assert all(r["ok"] for r in results(result)) and results(result)[1]["data"]["already_processed"] is True


def test_a_failed_refund_does_not_use_up_the_allowance(monkeypatch, conn):
    fake_model(monkeypatch, [
        reply([tool_block("a", "issue_refund", dict(REFUND, amount_cents=99999))], "tool_use"),        # too much: refused
        reply([tool_block("b", "issue_refund", REFUND)], "tool_use"),                                   # the corrected one
        reply([text_block("Done.")], "end_turn")])
    result = loop.run_agent("I want a refund for order 1001", customer_id=2, conn=conn)
    assert [r["ok"] for r in results(result)] == [False, True] and refunds_made(conn) == [(1001, 5000)]


def test_a_second_ticket_in_the_same_message_is_refused_even_if_it_is_identical(monkeypatch, conn):
    fake_model(monkeypatch, [
        reply([tool_block("a", "escalate_to_human", TICKET), tool_block("b", "escalate_to_human", TICKET)], "tool_use"),
        reply([text_block("Done.")], "end_turn")])
    result = loop.run_agent("Please get me a human", customer_id=2, conn=conn)
    assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 1
    assert [r["error"]["code"] for r in results(result) if not r["ok"]] == ["WRITE_LIMIT_REACHED"]


def test_the_allowance_starts_again_with_the_next_customer_message(monkeypatch, conn):
    fake_model(monkeypatch, [
        reply([tool_block("a", "issue_refund", dict(REFUND, amount_cents=1000))], "tool_use"), reply([text_block("Done.")], "end_turn"),
        reply([tool_block("b", "issue_refund", dict(REFUND, amount_cents=1000))], "tool_use"), reply([text_block("Done again.")], "end_turn")])
    history = []
    for text in ("I want a refund of $10 on order 1001", "Please refund another $10 on that order"):
        result = loop.run_agent(text, history=history, customer_id=2, conn=conn)
        history = result.messages
    assert refunds_made(conn) == [(1001, 1000), (1001, 1000)]


def test_reading_tools_are_never_limited(monkeypatch, conn):
    fake_model(monkeypatch, [
        reply([tool_block(f"g{n}", "get_order", {"order_id": 1001}) for n in range(2)] + [tool_block("l", "list_customer_orders", {"limit": 5})], "tool_use"),
        reply([text_block("Here you go.")], "end_turn")])
    result = loop.run_agent("What are my orders?", customer_id=2, conn=conn)
    assert all(r["ok"] for r in results(result))
