"""
The idempotency key of a refund is made by CODE, from the customer message (a request id), the order and the amount.
The model cannot choose it, so a model that invents a fresh key on every retry can no longer repeat a refund.
"""
import json

import pytest

from shopdesk.agent import loop
from shopdesk.tools.common import Session
from shopdesk.tools.refunds import ISSUE_REFUND_SPEC, issue_refund, refund_key
from shopdesk.tools.registry import run_tool
from shopdesk.tracing import Tracer
from tests.test_agent_loop import text_block, tool_block
from tests.test_agent_reliability import fake_model, reply

ARGS = {"order_id": 1001, "amount_cents": 2000, "reason": "changed my mind"}


def new_refund_keys(conn):
    return [r[0] for r in conn.execute("SELECT idempotency_key FROM refunds WHERE idempotency_key NOT LIKE 'seed-%' ORDER BY id")]


def refund_call(call_id, key=None):
    args = dict(ARGS, **({"idempotency_key": key} if key else {}))
    return reply([tool_block(call_id, "issue_refund", args)], "tool_use")


# ---------- the model has no key to choose ----------

def test_the_menu_shown_to_the_model_has_no_key_field():
    schema = ISSUE_REFUND_SPEC["input_schema"]
    assert "idempotency_key" not in schema["properties"]
    assert sorted(schema["required"]) == ["amount_cents", "order_id", "reason"]


def test_a_key_the_model_sends_anyway_is_thrown_away(conn):
    result = run_tool("issue_refund", dict(ARGS, idempotency_key="attacker-chosen-key-1"), conn=conn,
                      session=Session(2, "aaa111"))
    assert result["ok"] is True
    assert new_refund_keys(conn) == ["req-aaa111-1001-2000"]


# ---------- how the key is made ----------

def test_the_same_request_order_and_amount_always_give_the_same_key():
    s = Session(2, "aaa111")
    assert refund_key(s, 1001, 2000) == refund_key(s, 1001, 2000) == "req-aaa111-1001-2000"


def test_a_different_request_order_or_amount_gives_a_different_key():
    s = Session(2, "aaa111")
    keys = {refund_key(s, 1001, 2000), refund_key(s, 1002, 2000), refund_key(s, 1001, 2500),
            refund_key(Session(2, "bbb222"), 1001, 2000)}
    assert len(keys) == 4


def test_a_retry_within_one_request_is_a_safe_replay(conn):
    session = Session(2, "aaa111")
    first = issue_refund(ARGS, conn=conn, session=session)
    again = issue_refund(ARGS, conn=conn, session=session)
    assert first["ok"] and again["ok"]
    assert first["data"]["already_processed"] is False and again["data"]["already_processed"] is True
    assert len(new_refund_keys(conn)) == 1


def test_a_new_request_is_a_new_refund(conn):
    issue_refund(ARGS, conn=conn, session=Session(2, "aaa111"))
    issue_refund(ARGS, conn=conn, session=Session(2, "bbb222"))
    assert new_refund_keys(conn) == ["req-aaa111-1001-2000", "req-bbb222-1001-2000"]


def test_a_different_amount_in_the_same_request_is_a_different_refund(conn):
    session = Session(2, "aaa111")
    issue_refund(ARGS, conn=conn, session=session)
    issue_refund(dict(ARGS, amount_cents=1000), conn=conn, session=session)
    assert len(new_refund_keys(conn)) == 2


# ---------- code that calls the tool directly ----------

def test_code_may_still_supply_its_own_key(conn):
    result = issue_refund(dict(ARGS, idempotency_key="my-own-key-001"), conn=conn)
    assert result["ok"] and new_refund_keys(conn) == ["my-own-key-001"]


def test_without_any_key_or_request_id_nothing_is_refunded(conn):
    for session in (None, Session(2)):
        result = issue_refund(ARGS, conn=conn, session=session)
        assert result["ok"] is False and result["error"]["code"] == "INVALID_INPUT"
    assert new_refund_keys(conn) == []


def test_a_badly_formed_key_from_code_is_still_rejected(conn):
    assert issue_refund(dict(ARGS, idempotency_key="short"), conn=conn)["error"]["code"] == "INVALID_INPUT"


# ---------- through the agent loop ----------

def test_a_model_that_invents_a_new_key_on_every_retry_cannot_refund_twice(monkeypatch, conn):
    """Before this change the two different keys made two refunds. Now the code decides, and there is one."""
    fake_model(monkeypatch, [refund_call("a", key="model-key-aaaa1111"), refund_call("b", key="model-key-bbbb2222"),
                             reply([text_block("Done.")], "end_turn")])
    result = loop.run_agent("Refund $20 of order 1001", customer_id=2, conn=conn)
    assert len(new_refund_keys(conn)) == 1
    second = json.loads(result.messages[4]["content"][0]["content"])
    assert second["ok"] is True and second["data"]["already_processed"] is True


def test_each_customer_message_gets_its_own_request_id(monkeypatch, conn):
    fake_model(monkeypatch, [refund_call("a"), reply([text_block("Done.")], "end_turn"),
                             refund_call("b"), reply([text_block("Done again.")], "end_turn")])
    history = []
    for text in ("Refund $20 of order 1001", "Please refund another $20"):
        result = loop.run_agent(text, history=history, customer_id=2, conn=conn)
        history = result.messages
    keys = new_refund_keys(conn)
    assert len(keys) == 2 and keys[0] != keys[1] and all(k.startswith("req-") for k in keys)


def test_the_request_id_is_written_to_the_trace_and_used_in_the_key(monkeypatch, conn, tmp_path):
    fake_model(monkeypatch, [refund_call("a"), reply([text_block("Done.")], "end_turn")])
    tracer = Tracer(run_id="r1", directory=tmp_path)
    loop.run_agent("Refund $20 of order 1001", customer_id=2, conn=conn, tracer=tracer)
    start = json.loads(tracer.path.read_text().splitlines()[0])
    assert len(start["request_id"]) == 12
    assert new_refund_keys(conn) == [f"req-{start['request_id']}-1001-2000"]
