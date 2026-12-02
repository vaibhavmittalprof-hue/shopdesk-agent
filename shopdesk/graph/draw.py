"""
Draw the agent graph FROM THE CODE.     python -m shopdesk.graph.draw

Prints the graph as Mermaid text and saves it to agent_graph.mmd. Paste the text into https://mermaid.live to see the picture.
If the graph and this picture ever disagree, the picture is right: it is generated from the real graph, not drawn by hand.
"""
from pathlib import Path

from shopdesk.agent.loop import MAX_COST_USD, MAX_STEPS
from shopdesk.graph.build import build_graph
from shopdesk.tracing import Tracer


def mermaid() -> str:
    graph = build_graph(None, Tracer(enabled=False), max_steps=MAX_STEPS, max_cost_usd=MAX_COST_USD, keep_recent_turns=3,
                        compact_tokens=2500, max_tool_chars=6000)
    return graph.get_graph().draw_mermaid()


if __name__ == "__main__":
    text = mermaid()
    Path("agent_graph.mmd").write_text(text, encoding="utf-8")
    print(text)
    print("\nSaved to agent_graph.mmd. Paste it into https://mermaid.live to see the picture.")
