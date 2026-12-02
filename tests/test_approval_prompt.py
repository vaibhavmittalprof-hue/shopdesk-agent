"""
In approval mode the model must be TOLD that a staff approval step exists. Without that, Haiku obeyed the older rule in the issue_refund
tool description ("hand large refunds to a human") and escalated before trying, so the staff-approval path was never reached (F21).
The paragraph exists only in approval mode: the loop's prompt, and the graph without approvals, are unchanged.
"""
import pytest

pytest.importorskip("langgraph")

from langgraph.checkpoint.memory import InMemorySaver                    # noqa: E402

from shopdesk import policy                                              # noqa: E402
from shopdesk.agent import loop                                          # noqa: E402
from shopdesk.agent.prompts import approval_rules, build_system_prompt   # noqa: E402
from shopdesk.graph import run_agent_graph                               # noqa: E402
from shopdesk.multi.specialists import TRANSFER_NAME, specialist_prompt  # noqa: E402
from shopdesk.tools.registry import tool_specs                           # noqa: E402
from tests.test_agent_loop import text_block, tool_block                 # noqa: E402
from tests.test_agent_reliability import reply                           # noqa: E402

MARK = "APPROVALS IN THIS CONVERSATION"


def final(text):
    return reply([text_block(text)], "end_turn")


def script(monkeypatch, *replies):
    queue, systems = list(replies), []

    def chat(messages, tools=None, system=None, on_retry=None, **kwargs):
        systems.append(system or "")
        return queue.pop(0)
    monkeypatch.setattr(loop, "chat", chat)
    return systems


# ---------- the text ----------

def test_the_paragraph_exists_only_when_asked_for_and_says_what_matters():
    assert MARK not in build_system_prompt(2) and MARK not in build_system_prompt(None)
    prompt = build_system_prompt(2, approvals=True)
    assert prompt.count(MARK) == 1
    for needed in ("$200.00", "call issue_refund, even if check_refund_eligibility says it needs approval", "Do not call escalate_to_human first",
                   "DECLINED_BY_CUSTOMER", "DECLINED_BY_STAFF", "REFUND_NEEDS_APPROVAL"):
        assert needed in prompt


def test_the_limit_in_the_paragraph_is_the_real_limit(monkeypatch):
    monkeypatch.setattr(policy, "APPROVAL_LIMIT_CENTS", 50000)
    assert "above $500.00 in total" in "\n".join(approval_rules())


def test_the_tool_description_is_untouched_the_override_lives_in_the_prompt():
    description = next(s for s in tool_specs() if s["name"] == "issue_refund")["description"]
    assert "hand those to a human with escalate_to_human" in description


# ---------- every place a prompt is built passes the mode along ----------

def test_the_graph_prompt_has_the_paragraph_with_approvals_and_not_without(monkeypatch, conn):
    systems = script(monkeypatch, final("Hello."), final("Hello."))
    run_agent_graph("Hi", customer_id=2, conn=conn, thread_id="a", checkpointer=InMemorySaver(), require_approval=True)
    run_agent_graph("Hi", customer_id=2, conn=conn)
    assert MARK in systems[0] and MARK not in systems[1]


def test_the_refunds_specialist_gets_the_paragraph_and_the_others_do_not():
    assert MARK in specialist_prompt("refunds", 2, approvals=True)
    assert MARK not in specialist_prompt("orders", 2, approvals=True) and MARK not in specialist_prompt("policy", 2, approvals=True)
    assert all(MARK not in specialist_prompt(r, 2) for r in ("orders", "policy", "refunds"))


@pytest.mark.parametrize("approvals", [True, False])
def test_the_router_gives_the_refunds_specialist_the_right_prompt(monkeypatch, conn, approvals):
    systems = script(monkeypatch, final("Hello."))
    saver = InMemorySaver()
    run_agent_graph("I want a refund for order 1001", customer_id=2, conn=conn, router="rules", thread_id="r" if approvals else None,
                    checkpointer=saver if approvals else None, require_approval=approvals)
    assert (MARK in systems[0]) is approvals and "REFUNDS specialist" in systems[0]


def test_a_hand_over_to_refunds_rebuilds_the_prompt_with_the_paragraph(monkeypatch, conn):
    systems = script(monkeypatch, reply([tool_block("t1", TRANSFER_NAME, {"to": "refunds", "note": "wants a refund"})], "tool_use"), final("Done."))
    run_agent_graph("Where is order 1001?", customer_id=2, conn=conn, router="rules", thread_id="h", checkpointer=InMemorySaver(), require_approval=True)
    assert "ORDERS specialist" in systems[0] and MARK not in systems[0]                 # the first specialist cannot refund: no paragraph
    assert "REFUNDS specialist" in systems[1] and MARK in systems[1]                    # the second can, and now knows about the approvals
