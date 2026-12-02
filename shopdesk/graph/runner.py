"""
run_agent_graph: the same call as run_agent (shopdesk/agent/loop.py), but the work is done by the graph.

Optional extras that give the graph a memory and a pause button:
    checkpointer, thread_id   where the state is saved after every step, and which saved conversation to continue.
                              With a thread, you do NOT pass `history`: the saved state is the history.
    router                    None = the single agent. "rules" or "llm" = the multi-agent version: a router picks a specialist
                              (orders, policy or refunds) for each customer message. result.routes says who handled it.
    require_approval          the CUSTOMER must confirm the exact amount of every refund. The run PAUSES (stop_reason
                              "awaiting_approval", and `result.approval` says what is being asked). Answer with resume_agent_graph.
"""
from contextlib import contextmanager
from dataclasses import dataclass

from langgraph.types import Command

from shopdesk.agent.context import compact_tokens_from_env, keep_turns_from_env, max_tool_chars_from_env
from shopdesk.agent.loop import MAX_COST_USD, MAX_STEPS, AgentResult
from shopdesk.graph.build import build_graph, recursion_limit_for
from shopdesk.graph.state import facts_from_plain, facts_to_plain, object_messages, plain_messages
from shopdesk.tracing import Tracer


@dataclass
class GraphResult(AgentResult):
    approval: dict | None = None       # while the run is paused: exactly what the person is being asked
    routes: list | None = None         # multi-agent only, this customer message: the specialist chosen, then each hand-over ("orders>refunds")


@contextmanager
def open_checkpointer(path):
    """A SQLite file that keeps the saved conversations. Use it in a `with` block; closing it releases the file."""
    from langgraph.checkpoint.sqlite import SqliteSaver
    with SqliteSaver.from_conn_string(str(path)) as saver:
        yield saver


def decision_for(shown: dict, approved: bool, by: str | None = None) -> dict:
    """
    The answer to give resume_agent_graph. It repeats what was SHOWN: "for" (the order and the amount) and "kind" (which question it
    answers), so a yes can only ever apply to the exact thing the person looked at. A STAFF question must be answered by a staff
    identity, written "staff:name" (for example "staff:anna"); the customer's own answer can never stand in for it.
    """
    if shown["kind"] == "staff_approval":
        if not by or not by.startswith("staff:") or len(by) <= len("staff:"):
            raise ValueError('a staff approval must come from a staff identity, for example by="staff:anna" (not an empty name, and never "customer")')
    else:
        by = by or "customer"
    return {"approved": bool(approved), "for": list(shown["for"]), "kind": shown["kind"], "by": by}


def _settings(max_steps, max_cost_usd, keep_recent_turns, compact_tokens, max_tool_chars):
    return dict(max_steps=max_steps, max_cost_usd=max_cost_usd,
                keep_recent_turns=keep_turns_from_env() if keep_recent_turns == "default" else keep_recent_turns,
                compact_tokens=compact_tokens_from_env() if compact_tokens == "default" else compact_tokens,
                max_tool_chars=max_tool_chars_from_env() if max_tool_chars == "default" else max_tool_chars)


def _config(thread_id, max_steps):
    config = {"recursion_limit": recursion_limit_for(max_steps)}
    if thread_id is not None:
        config["configurable"] = {"thread_id": thread_id}
    return config


def _result(graph, config, tracer, returned, saved) -> GraphResult:
    """Turn what the graph ended with into a result: finished, or PAUSED waiting for a person."""
    snapshot = graph.get_state(config) if saved else None
    values = snapshot.values if saved else returned
    paused = bool(snapshot and snapshot.next)
    messages, facts = object_messages(values["messages"]), facts_from_plain(values["facts"])
    path = str(tracer.path) if tracer.enabled else ""
    if paused:
        shown = snapshot.tasks[0].interrupts[0].value
        tracer.event("approval_requested", approval_kind=shown["kind"], order_id=shown["order_id"],     # (not **shown: "kind" is Tracer.event's own argument)
                     amount_cents=shown["amount_cents"], text=shown["text"])
        return GraphResult("", messages, values["steps"], "awaiting_approval", values["tokens_in"], values["tokens_out"],
                           values["cost"], tracer.run_id, path, facts, shown, list(values.get("route_log") or []))
    return GraphResult(values["final_text"], messages, values["steps"], values["stop_reason"], values["tokens_in"],
                       values["tokens_out"], values["cost"], tracer.run_id, path, facts, None, list(values.get("route_log") or []))


def pending_approval(*, thread_id, checkpointer):
    """What a saved conversation is waiting to be asked, or None. (Works in a brand-new process: it only reads the save file.)"""
    graph = build_graph(None, Tracer(enabled=False), max_steps=MAX_STEPS, max_cost_usd=MAX_COST_USD, keep_recent_turns=None,
                        compact_tokens=None, max_tool_chars=None, checkpointer=checkpointer)
    snapshot = graph.get_state(_config(thread_id, MAX_STEPS))
    return snapshot.tasks[0].interrupts[0].value if snapshot.next else None


def run_agent_graph(user_message, history=None, customer_id=None, max_steps=MAX_STEPS, conn=None, verbose=False,
                    tracer=None, max_cost_usd=MAX_COST_USD, state=None, keep_recent_turns="default",
                    compact_tokens="default", max_tool_chars="default", read_only=False, *,
                    thread_id=None, checkpointer=None, require_approval=False, router=None) -> GraphResult:
    """(`verbose` is accepted so the call matches run_agent, and ignored: read the trace instead.)"""
    if (checkpointer is None) != (thread_id is None):
        raise ValueError("a checkpointer and a thread_id go together: give both, or neither")
    if require_approval and checkpointer is None:
        raise ValueError("require_approval needs a checkpointer and a thread_id: a paused conversation has to be saved somewhere")
    if router not in (None, "rules", "llm"):
        raise ValueError('router must be None (one agent), "rules" or "llm"')
    tracer = tracer or Tracer(enabled=False)
    settings = _settings(max_steps, max_cost_usd, keep_recent_turns, compact_tokens, max_tool_chars)
    graph = build_graph(conn, tracer, checkpointer=checkpointer, router_mode=router, **settings)
    config = _config(thread_id, max_steps)
    if checkpointer is not None and graph.get_state(config).next:
        raise ValueError("this conversation is waiting for an approval: answer it with resume_agent_graph before sending a new message")

    inputs = {"user_message": user_message, "customer_id": customer_id, "can_write": not read_only,
              "require_approval": require_approval, "router_mode": router or ""}
    if history is not None:
        inputs["messages"] = plain_messages(history)
    if state is not None:
        if state.customer_id != customer_id:
            raise ValueError("this SessionState belongs to a different customer")
        inputs["facts"] = facts_to_plain(state)

    returned = graph.invoke(inputs, config)
    return _result(graph, config, tracer, returned, saved=checkpointer is not None)


def resume_agent_graph(decision, *, thread_id, checkpointer, conn=None, tracer=None, max_steps=MAX_STEPS,
                       max_cost_usd=MAX_COST_USD, keep_recent_turns="default", compact_tokens="default",
                       max_tool_chars="default", router="auto") -> GraphResult:
    """
    Answer the question a paused conversation is asking (build `decision` with decision_for). The run carries on from exactly where
    it stopped, in this process or in a brand-new one. The result is the finished run, or another pause.
    """
    tracer = tracer or Tracer(enabled=False)
    settings = _settings(max_steps, max_cost_usd, keep_recent_turns, compact_tokens, max_tool_chars)
    config = _config(thread_id, max_steps)
    if router == "auto":                  # a paused conversation must continue in the SAME kind of graph it started in: read it from the save
        peek = build_graph(None, Tracer(enabled=False), checkpointer=checkpointer, router_mode=None, **settings)
        router = (peek.get_state(config).values.get("router_mode") or None)
    graph = build_graph(conn, tracer, checkpointer=checkpointer, router_mode=router, **settings)
    if not graph.get_state(config).next:
        raise ValueError("nothing is waiting for an answer on this thread")
    if decision is None:                 # no answer is a NO. (LangGraph 1.2.16 would crash on resume=None with an UnboundLocalError.)
        decision = {"approved": False, "by": "no answer"}
    graph.invoke(Command(resume=decision), config)
    return _result(graph, config, tracer, None, saved=True)
