"""
The agent as a LangGraph graph (Module 8). The hand-built loop in shopdesk/agent/loop.py stays as the baseline.

Strict mode is switched on BEFORE LangGraph is imported: saved state is read back with a restricted decoder, so a tampered
checkpoint file cannot run code when it is loaded. (Our state is plain data, so strict mode costs us nothing.)
"""
import os

os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

try:
    from shopdesk.graph.runner import (GraphResult, decision_for, open_checkpointer, pending_approval,      # noqa: E402,F401
                                       resume_agent_graph, run_agent_graph)
    IMPORT_ERROR = None
except ModuleNotFoundError as exc:                    # LangGraph itself is not installed: say so clearly instead of crashing
    if not (exc.name or "").startswith("langgraph"):
        raise
    GraphResult = decision_for = open_checkpointer = pending_approval = resume_agent_graph = run_agent_graph = None
    IMPORT_ERROR = exc
