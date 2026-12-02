"""
Is LangGraph installed, and does the graph agent work on THIS computer?     python -m shopdesk.graph.check

It needs no API key and no network: a pretend model plays the agent, a temporary database plays the shop. It checks that
  1. LangGraph and its SQLite saver import,
  2. the agent graph runs a whole customer message (a tool call, then an answer),
  3. the conversation is SAVED, and a brand-new connection and graph continue it (what "survives a restart" means),
  4. a refund PAUSES for the customer's confirmation, and the pause survives a restart too.
"""
import importlib.metadata
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace


def _versions():
    out = []
    for package in ("langgraph", "langgraph-checkpoint", "langgraph-checkpoint-sqlite"):
        try:
            out.append(f"{package} {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            out.append(f"{package} MISSING")
    return out


def main() -> bool:
    import shopdesk.graph as graph_package

    print(f"Python {sys.version.split()[0]}")
    for line in _versions():
        print(f"  {line}")
    if graph_package.IMPORT_ERROR is not None:
        print(f"\nFAILED: LangGraph is not installed in this environment ({graph_package.IMPORT_ERROR}).")
        print("Install it with:   pip install langgraph langgraph-checkpoint-sqlite")
        return False

    from data.seed import main as seed_db
    from shopdesk.agent import loop
    from shopdesk.db import get_connection
    from shopdesk.graph import open_checkpointer, run_agent_graph

    def block(**fields):
        return SimpleNamespace(**fields)

    def reply(content, stop_reason, tokens=100):
        return SimpleNamespace(content=content, stop_reason=stop_reason, model="pretend",
                               usage=SimpleNamespace(input_tokens=tokens, output_tokens=20))

    script = [
        reply([block(type="tool_use", id="t1", name="get_order", input={"order_id": 1001})], "tool_use"),
        reply([block(type="text", text="Order 1001 was delivered.")], "end_turn"),
        reply([block(type="text", text="Anything else?")], "end_turn"),
    ]
    seen = []

    def pretend_model(messages, tools=None, system=None, on_retry=None):
        seen.append(len(messages))
        return script.pop(0)

    real_chat, loop.chat = loop.chat, pretend_model
    try:
        with tempfile.TemporaryDirectory() as folder:
            seed_db(Path(folder) / "shop.db", verbose=False)
            conn = get_connection(Path(folder) / "shop.db")
            save_file = Path(folder) / "saved.db"

            with open_checkpointer(save_file) as saver:
                first = run_agent_graph("Where is order 1001?", customer_id=2, conn=conn, thread_id="t1", checkpointer=saver)
            assert first.text == "Order 1001 was delivered." and first.stop_reason == "end_turn", first
            assert 1001 in first.state.orders, "the facts should have been recorded"
            print("\n  1. the graph ran a whole customer message (a tool call, then an answer): OK")

            with open_checkpointer(save_file) as saver:             # a NEW connection and a NEW graph: as after a restart
                second = run_agent_graph("Thanks!", customer_id=2, conn=conn, thread_id="t1", checkpointer=saver)
            assert second.text == "Anything else?"
            assert seen[-1] == 5, f"the second turn should have seen the 4 saved messages plus the new one, saw {seen[-1]}"
            assert 1001 in second.state.orders, "the saved facts should have come back"
            print("  2. the conversation was saved, and a new connection and graph continued it: OK")

            def stateless_model(messages, tools=None, system=None, on_retry=None):          # looks only at the messages, like a real model
                last = messages[-1]
                if isinstance(last["content"], str):
                    return reply([block(type="tool_use", id="t9", name="issue_refund",
                                        input={"order_id": 1001, "amount_cents": 2000, "reason": "kept the shirt"})], "tool_use")
                return reply([block(type="text", text="Refund made.")], "end_turn")

            loop.chat = stateless_model
            from shopdesk.graph import decision_for, pending_approval, resume_agent_graph
            before = conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0]
            with open_checkpointer(save_file) as saver:
                paused = run_agent_graph("I would like a refund of $20 on order 1001", customer_id=2, conn=conn, thread_id="t2",
                                         checkpointer=saver, require_approval=True)
            assert paused.stop_reason == "awaiting_approval", paused.stop_reason
            assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == before, "nothing may be refunded while paused"
            with open_checkpointer(save_file) as saver:                                      # closed and reopened: as after a restart
                shown = pending_approval(thread_id="t2", checkpointer=saver)
                assert shown and shown["for"] == [1001, 2000], shown
                done = resume_agent_graph(decision_for(shown, True), thread_id="t2", checkpointer=saver, conn=conn)
            assert done.text == "Refund made." and conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == before + 1
            print("  3. a refund PAUSED for the customer, survived closing and reopening the save file, and was made once after the yes: OK")

            def large_model(messages, tools=None, system=None, on_retry=None):
                if isinstance(messages[-1]["content"], str):
                    return reply([block(type="tool_use", id="t10", name="issue_refund",
                                        input={"order_id": 1010, "amount_cents": 250000, "reason": "stopped working"})], "tool_use")
                return reply([block(type="text", text="Large refund made.")], "end_turn")

            loop.chat = large_model
            before = conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0]
            with open_checkpointer(save_file) as saver:
                asked = run_agent_graph("I would like a full refund of my laptop, order 1010", customer_id=1, conn=conn,
                                        thread_id="t3", checkpointer=saver, require_approval=True)
            assert asked.approval["kind"] == "customer_confirmation", asked.approval
            with open_checkpointer(save_file) as saver:                                      # restart 1: the customer says yes
                asked = resume_agent_graph(decision_for(pending_approval(thread_id="t3", checkpointer=saver), True),
                                           thread_id="t3", checkpointer=saver, conn=conn)
            assert asked.stop_reason == "awaiting_approval" and asked.approval["kind"] == "staff_approval", asked.approval
            assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == before, "nothing may be refunded before staff approve"
            with open_checkpointer(save_file) as saver:                                      # restart 2: a staff member says yes
                done = resume_agent_graph(decision_for(pending_approval(thread_id="t3", checkpointer=saver), True, by="staff:check"),
                                          thread_id="t3", checkpointer=saver, conn=conn)
            assert done.text == "Large refund made." and conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == before + 1
            print("  4. a LARGE refund asked the customer, then STAFF, survived two restarts, and was made once: OK")
            conn.close()
    except Exception as exc:
        print(f"\nFAILED: {type(exc).__name__}: {exc}")
        return False
    finally:
        loop.chat = real_chat

    print("\nOK: the graph agent works on this computer, and its saved conversations AND its pauses survive closing and reopening the file.")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
