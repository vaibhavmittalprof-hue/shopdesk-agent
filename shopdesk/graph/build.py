"""The graph: four nodes, and the arrows (edges) between them. A checkpointer, if given, saves the state after every step."""
from langgraph.graph import END, START, StateGraph

from shopdesk.graph.nodes import make_nodes
from shopdesk.graph.state import AgentState


def after_agent(state) -> str:
    """After the model call: finished (an answer, or a stop), or on to the approval step, which passes straight through if nothing needs a yes."""
    return "finish" if state.get("done") else "approval"


def after_approval(state) -> str:
    """After an answer: back to ask about the next refund that needs one, or on to run the tools."""
    return "approval" if state.get("approval_open") else "tools"


def after_tools(state) -> str:
    """After the tools: finished (the loop detector gave up), or back to the model with the results."""
    return "finish" if state.get("done") else "agent"


def recursion_limit_for(max_steps: int) -> int:
    """
    LangGraph stops a run after this many graph steps (its own guard against endless loops; the default is 25, and it must be set
    at the top level of the config). One model call and its tools use two steps, so leave generous room above our own step cap.
    """
    return max(60, 4 * max_steps + 10)


def build_graph(conn, tracer, *, max_steps, max_cost_usd, keep_recent_turns, compact_tokens, max_tool_chars, checkpointer=None,
                router_mode=None):
    """router_mode None = the single agent. "rules" or "llm" adds a router in front, and the agent becomes three specialists."""
    nodes = make_nodes(conn, tracer, max_steps=max_steps, max_cost_usd=max_cost_usd, keep_recent_turns=keep_recent_turns,
                       compact_tokens=compact_tokens, max_tool_chars=max_tool_chars, router_mode=router_mode)
    graph = StateGraph(AgentState)
    for name, function in nodes.items():
        graph.add_node(name, function)
    graph.add_edge(START, "prepare")
    if router_mode:
        graph.add_edge("prepare", "router")
        graph.add_edge("router", "agent")
    else:
        graph.add_edge("prepare", "agent")
    graph.add_conditional_edges("agent", after_agent, {"approval": "approval", "finish": "finish"})
    graph.add_conditional_edges("approval", after_approval, {"approval": "approval", "tools": "tools"})
    graph.add_conditional_edges("tools", after_tools, {"agent": "agent", "finish": "finish"})
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)
