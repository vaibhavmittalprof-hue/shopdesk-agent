"""What is specific to the graph version: plain-data state, its shape, and conversations that are SAVED and continue after a restart."""
import json
import os

import pytest

pytest.importorskip("langgraph")

from langgraph.checkpoint.memory import InMemorySaver                   # noqa: E402

from shopdesk.agent import loop                                          # noqa: E402
from shopdesk.agent.context import SessionState                         # noqa: E402
from shopdesk.graph import check, run_agent_graph                        # noqa: E402
from shopdesk.graph import open_checkpointer                             # noqa: E402
from shopdesk.graph.build import build_graph, recursion_limit_for        # noqa: E402
from shopdesk.graph.state import (AgentState, facts_from_plain, facts_to_plain, object_messages,   # noqa: E402
                                  plain_messages)
from shopdesk.tracing import Tracer                                      # noqa: E402
from tests.test_agent_loop import text_block, tool_block                 # noqa: E402
from tests.test_agent_reliability import reply                           # noqa: E402

REFUND = {"order_id": 1001, "amount_cents": 1000, "reason": "kept the shirt"}


def final(text):
    return reply([text_block(text)], "end_turn")


def tool(call_id, name, args):
    return reply([tool_block(call_id, name, args)], "tool_use")


def script(monkeypatch, *replies):
    """A pretend model that plays the replies in order and records what it was shown (a copy of the messages)."""
    queue, seen = list(replies), []

    def chat(messages, tools=None, system=None, on_retry=None):
        seen.append({"messages": list(messages), "system": system})
        return queue.pop(0)
    monkeypatch.setattr(loop, "chat", chat)
    return seen


def refunds_made(conn):
    return [tuple(r) for r in conn.execute("SELECT order_id, amount_cents FROM refunds WHERE idempotency_key NOT LIKE 'seed-%' ORDER BY id")]


# ---------- the graph's shape ----------

def test_the_graph_has_the_nodes_and_edges_we_designed(conn):
    graph = build_graph(conn, Tracer(enabled=False), max_steps=8, max_cost_usd=0.1, keep_recent_turns=3, compact_tokens=2500,
                        max_tool_chars=6000).get_graph()
    assert set(graph.nodes) == {"__start__", "prepare", "agent", "approval", "tools", "finish", "__end__"}
    assert {(e.source, e.target, bool(e.conditional)) for e in graph.edges} == {
        ("__start__", "prepare", False), ("prepare", "agent", False),
        ("agent", "approval", True), ("agent", "finish", True),
        ("approval", "approval", True), ("approval", "tools", True),
        ("tools", "agent", True), ("tools", "finish", True),
        ("finish", "__end__", False)}


def test_the_graph_can_draw_itself(conn):
    mermaid = build_graph(conn, Tracer(enabled=False), max_steps=8, max_cost_usd=0.1, keep_recent_turns=3, compact_tokens=2500,
                          max_tool_chars=6000).get_graph().draw_mermaid()
    assert all(name in mermaid for name in ("prepare", "agent", "approval", "tools", "finish"))


# ---------- the state is plain data ----------

def test_the_saved_state_is_plain_data_and_only_has_the_fields_we_declared(monkeypatch, conn):
    script(monkeypatch, tool("t1", "get_order", {"order_id": 1001}), tool("r1", "issue_refund", REFUND), final("Done."))
    saver = InMemorySaver()
    graph = build_graph(conn, Tracer(enabled=False), max_steps=8, max_cost_usd=0.1, keep_recent_turns=3, compact_tokens=2500,
                        max_tool_chars=6000, checkpointer=saver)
    config = {"configurable": {"thread_id": "t"}, "recursion_limit": 60}
    graph.invoke({"user_message": "I want a refund of $10 on order 1001", "customer_id": 2, "can_write": True}, config)
    values = graph.get_state(config).values
    assert json.loads(json.dumps(values)) == values                       # survives a round trip through JSON: nothing but plain data
    assert set(values) <= set(AgentState.__annotations__)
    assert values["facts"]["refunds"][0]["order_id"] == 1001 and values["done"] is True


def test_facts_survive_the_trip_to_plain_data_and_back_with_integer_keys():
    state = SessionState(2)
    state.record("get_order", {}, {"ok": True, "data": {"order_id": 1001, "status": "delivered", "total_cents": 5000}})
    state.record("issue_refund", {}, {"ok": True, "data": {"refund_id": 3, "order_id": 1001, "amount_cents": 1000,
                                                           "idempotency_key": "req-x-1001-1000", "order_remaining_cents": 4000}})
    state.record("escalate_to_human", {"reason": "OTHER"}, {"ok": True, "data": {"ticket_id": 7}})
    plain = facts_to_plain(state)
    assert json.loads(json.dumps(plain)) == plain
    again = facts_from_plain(plain)
    assert (again.customer_id, again.orders, again.refunds, again.tickets) == (state.customer_id, state.orders, state.refunds, state.tickets)
    assert 1001 in again.orders and 3 in again.refunds and 7 in again.tickets


def test_messages_become_plain_data_and_come_back_as_objects_without_changing_the_original():
    original = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": [text_block("hello"), tool_block("t1", "get_order", {"order_id": 1})]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "{}", "is_error": False}]}]
    plain = plain_messages(original)
    assert json.loads(json.dumps(plain)) == plain and plain[1]["content"][1] == {"type": "tool_use", "id": "t1", "name": "get_order", "input": {"order_id": 1}}
    assert original[1]["content"][0].text == "hello"                       # the original still holds objects
    objects = object_messages(plain)
    assert objects[1]["content"][0].text == "hello" and objects[1]["content"][1].name == "get_order"
    assert objects[2]["content"][0]["tool_use_id"] == "t1"                 # tool results stay plain dictionaries
    assert plain_messages(objects) == plain


def test_saved_conversations_are_read_back_in_strict_mode():
    assert os.environ["LANGGRAPH_STRICT_MSGPACK"] == "true"


# ---------- conversations that continue after a restart ----------

def test_a_conversation_continues_in_a_new_connection_and_a_new_graph(monkeypatch, conn, tmp_path):
    seen = script(monkeypatch, tool("t1", "get_order", {"order_id": 1001}), tool("r1", "issue_refund", REFUND), final("Refunded $10."),
                  final("You are welcome."))
    save_file = tmp_path / "saved.db"
    with open_checkpointer(save_file) as saver:
        first = run_agent_graph("I want a refund of $10 on order 1001", customer_id=2, conn=conn, thread_id="c1", checkpointer=saver)
    assert first.text == "Refunded $10." and refunds_made(conn) == [(1001, 1000)]
    with open_checkpointer(save_file) as saver:                            # everything closed and rebuilt, as after a restart
        second = run_agent_graph("Thanks!", customer_id=2, conn=conn, thread_id="c1", checkpointer=saver)
    assert second.text == "You are welcome."
    assert len(seen[-1]["messages"]) == 7                                  # the 6 saved messages and the new one
    assert "ALREADY ISSUED" in seen[-1]["system"]                          # the facts came back too
    assert 1001 in second.state.orders and len(second.state.refunds) == 1


def test_two_threads_do_not_share_a_conversation(monkeypatch, conn):
    seen = script(monkeypatch, final("A1"), final("B1"), final("A2"))
    saver = InMemorySaver()
    run_agent_graph("first thread message", customer_id=2, conn=conn, thread_id="a", checkpointer=saver)
    run_agent_graph("second thread message", customer_id=2, conn=conn, thread_id="b", checkpointer=saver)
    run_agent_graph("first thread again", customer_id=2, conn=conn, thread_id="a", checkpointer=saver)
    assert [len(call["messages"]) for call in seen] == [1, 1, 3]


def test_a_saved_conversation_belongs_to_one_customer(monkeypatch, conn):
    script(monkeypatch, final("Hello."), final("never reached"))
    saver = InMemorySaver()
    run_agent_graph("Hi", customer_id=2, conn=conn, thread_id="mine", checkpointer=saver)
    with pytest.raises(ValueError, match="different customer"):
        run_agent_graph("Hi, I am someone else", customer_id=3, conn=conn, thread_id="mine", checkpointer=saver)


def test_a_checkpointer_and_a_thread_id_go_together(conn):
    with pytest.raises(ValueError, match="go together"):
        run_agent_graph("Hi", customer_id=2, conn=conn, thread_id="t")
    with pytest.raises(ValueError, match="go together"):
        run_agent_graph("Hi", customer_id=2, conn=conn, checkpointer=InMemorySaver())


def test_a_failed_message_does_not_break_the_conversation(monkeypatch, conn):
    queue, seen = [RuntimeError("the model is down"), final("Back again.")], []

    def flaky(messages, tools=None, system=None, on_retry=None):
        seen.append(len(messages))
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
    monkeypatch.setattr(loop, "chat", flaky)
    saver = InMemorySaver()
    first = run_agent_graph("Hello?", customer_id=2, conn=conn, thread_id="t", checkpointer=saver)
    assert first.stop_reason == "model_error"
    second = run_agent_graph("Hello again?", customer_id=2, conn=conn, thread_id="t", checkpointer=saver)
    assert second.stop_reason == "end_turn" and second.text == "Back again."
    assert seen == [1, 2]                                                  # the unanswered first message was kept


# ---------- the per-message rules start again with every customer message, even on a saved conversation ----------

def test_the_write_limit_starts_again_with_the_next_message_on_a_saved_conversation(monkeypatch, conn):
    script(monkeypatch, tool("a", "issue_refund", REFUND), final("Done."), tool("b", "issue_refund", REFUND), final("Done again."))
    saver = InMemorySaver()
    for text in ("I want a refund of $10 on order 1001", "Please refund another $10 on that order"):
        result = run_agent_graph(text, customer_id=2, conn=conn, thread_id="t", checkpointer=saver)
        assert result.stop_reason == "end_turn"
    assert refunds_made(conn) == [(1001, 1000), (1001, 1000)]


def test_the_loop_detector_starts_again_with_the_next_message_on_a_saved_conversation(monkeypatch, conn):
    same = {"order_id": 1001}
    script(monkeypatch, tool("a", "get_order", same), tool("b", "get_order", same), final("One."),
           tool("c", "get_order", same), tool("d", "get_order", same), final("Two."))
    saver = InMemorySaver()
    for text in ("Where is order 1001?", "And now?"):
        result = run_agent_graph(text, customer_id=2, conn=conn, thread_id="t", checkpointer=saver)
        assert result.stop_reason == "end_turn" and "REPEATED_CALL" not in json.dumps(result.messages, default=lambda o: vars(o))


def test_each_message_gets_its_own_counters_and_request_id(monkeypatch, conn, tmp_path):
    script(monkeypatch, tool("a", "get_order", {"order_id": 1001}), final("One."), final("Two."))
    saver = InMemorySaver()
    ids, results = [], []
    for n, text in enumerate(("Where is order 1001?", "Thanks")):
        tracer = Tracer(run_id=f"m{n}", directory=tmp_path)
        results.append(run_agent_graph(text, customer_id=2, conn=conn, thread_id="t", checkpointer=saver, tracer=tracer))
        ids.append(json.loads(tracer.path.read_text().splitlines()[0])["request_id"])
    assert ids[0] != ids[1]
    assert [r.steps for r in results] == [2, 1]                            # not 2 and 3
    assert results[1].input_tokens == 1000                                 # one call's worth, not the running total


# ---------- limits and the environment check ----------

def test_a_long_run_stops_on_our_step_cap_and_never_hits_langgraphs_recursion_limit(monkeypatch, conn):
    script(monkeypatch, *[tool(f"t{n}", "list_customer_orders", {"limit": n + 1}) for n in range(40)])
    result = run_agent_graph("List my orders", customer_id=2, conn=conn, max_steps=30)
    assert result.stop_reason == "max_steps" and result.steps == 30
    assert recursion_limit_for(8) >= 60 and recursion_limit_for(30) > 2 * 30


def test_verbose_is_accepted_like_in_the_loop(monkeypatch, conn):
    script(monkeypatch, final("Hello."))
    assert run_agent_graph("Hi", customer_id=2, conn=conn, verbose=True).text == "Hello."


def test_the_environment_check_passes_here():
    assert check.main() is True


def test_the_drawing_tool_draws_the_real_graph():
    from shopdesk.graph import draw
    text = draw.mermaid()
    assert "prepare" in text and "agent" in text and "tools" in text and "finish" in text and "-->" in text


# ---------- what the real model adapters receive ----------

def test_the_open_model_adapter_sends_the_same_request_for_plain_and_object_messages():
    """The loop hands the adapter objects, the graph hands it plain dictionaries. The server must see the same thing."""
    from shopdesk.llm_openai import chat_openai_compat
    from tests.test_open_models import fake_server, reply as server_reply

    as_objects = [{"role": "user", "content": "Where is order 1001?"},
                  {"role": "assistant", "content": [text_block("Let me look."), tool_block("t1", "get_order", {"order_id": 1001})]},
                  {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": '{"ok": true}', "is_error": False}]},
                  {"role": "assistant", "content": [text_block("It was delivered.")]},
                  {"role": "user", "content": "Thanks"}]
    as_plain = plain_messages(as_objects)
    bodies = []
    for messages in (as_objects, as_plain):
        transport, seen = fake_server(server_reply("You are welcome."))
        chat_openai_compat(messages, system="Be kind.", transport=transport, sleep=lambda seconds: None)
        bodies.append(seen[0]["body"]["messages"])
    assert bodies[0] == bodies[1] and len(bodies[0]) == 6                  # the system message and the five conversation messages


def test_the_anthropic_library_accepts_plain_message_dictionaries():
    """Plain dictionaries are the library's own native format, so the graph's messages need no conversion. Checked on a captured request."""
    anthropic = pytest.importorskip("anthropic")
    try:                                            # newer versions of the library use their own copy of the HTTP library
        import httpx2 as http
    except ImportError:
        import httpx as http
    captured = []

    def handler(request):
        captured.append(json.loads(request.content))
        return http.Response(200, json={"id": "m1", "type": "message", "role": "assistant", "model": "claude-haiku-4-5-20251001",
                                        "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "stop_sequence": None,
                                        "usage": {"input_tokens": 5, "output_tokens": 2}})
    try:
        client = anthropic.Anthropic(api_key="not-a-real-key", http_client=http.Client(transport=http.MockTransport(handler)))
    except TypeError:
        pytest.skip("this version of the anthropic library takes a different kind of HTTP client")
    messages = plain_messages([{"role": "user", "content": "Where is order 1001?"},
                               {"role": "assistant", "content": [text_block("Let me look."), tool_block("t1", "get_order", {"order_id": 1001})]},
                               {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "{}", "is_error": False}]}])
    client.messages.create(model="claude-haiku-4-5-20251001", max_tokens=100, messages=messages)
    assert captured[0]["messages"] == messages                            # sent exactly as given, with no extra or missing fields
