"""
The graph's state, and the conversions between our agent's objects and PLAIN DATA.

Everything saved in a checkpoint must be plain data: dictionaries, lists, strings, numbers, booleans and None. So:
  * the model's reply blocks are turned into dictionaries before they are stored;
  * SessionState (integer-keyed dictionaries) is stored as lists;
  * a database connection, a tracer or a model client is NEVER part of the state; they are handed to the nodes when the graph is built.
"""
from types import SimpleNamespace
from typing import TypedDict

from shopdesk.agent.context import SessionState
from shopdesk.tracing import block_to_dict


class AgentState(TypedDict, total=False):
    # the conversation
    messages: list           # plain dicts, in our own message format (replaced as a whole, because compaction rewrites the list)
    # who this is, and what is true so far
    customer_id: int | None
    facts: dict              # SessionState as plain data: orders, refunds, tickets
    # input for this customer message
    user_message: str
    can_write: bool
    require_approval: bool   # input: the CUSTOMER must confirm the exact amount of every refund (needs a saved conversation)
    # set by `prepare` for this customer message
    system: str
    request_id: str
    refund_requested: bool | None
    started_at: float
    # per-message counters (reset by `prepare`)
    steps: int               # model calls made so far
    tokens_in: int
    tokens_out: int
    cost: float
    call_counts: dict        # '<tool>|<arguments as JSON>' -> times seen (loop detection)
    writes_done: dict        # tool name -> list of the signatures of the writes already made (the per-message write limit)
    blocked_calls: int
    approvals: dict          # what the customer answered for THIS message: {"confirmed": [[order, cents]], "declined": [[order, cents]]}
    approval_open: bool      # True while another refund still waits for an answer
    # the multi-agent version only (empty in the single agent)
    router_mode: str         # input: "" (one agent), "rules" or "llm"; saved so a paused conversation resumes with the same graph
    route: str               # the specialist handling this conversation; REMEMBERED between customer messages
    route_log: list          # this message: the specialist chosen, then each hand-over ("orders>refunds")
    handoffs: int            # hand-overs so far in this message
    # how it ended
    done: bool               # True once this customer message is finished (stop_reason and final_text are then set)
    stop_reason: str
    final_text: str


# ---------- messages ----------

def plain_block(block) -> dict:
    """One content block as a plain dictionary (objects from a model library become dicts; dicts are copied)."""
    if isinstance(block, dict):
        return dict(block)
    return block_to_dict(block)


def plain_messages(messages) -> list:
    """A copy of a conversation that contains only plain data."""
    out = []
    for message in messages or []:
        content = message["content"]
        if isinstance(content, list):
            content = [plain_block(block) for block in content]
        out.append({"role": message["role"], "content": content})
    return out


def object_messages(messages) -> list:
    """
    The same conversation with the assistant's blocks as objects (block.type, block.text, block.name ...), which is the shape
    the hand-built loop returns and the shape the rest of the project (the exam grader, the tests) reads.
    """
    out = []
    for message in messages:
        content = message["content"]
        if message["role"] == "assistant" and isinstance(content, list):
            content = [SimpleNamespace(**block) for block in content]
        out.append({"role": message["role"], "content": content})
    return out


# ---------- facts (SessionState) ----------

def facts_to_plain(state: SessionState) -> dict:
    return {
        "customer_id": state.customer_id,
        "orders": [{"id": key, **value} for key, value in sorted(state.orders.items())],
        "refunds": [{"id": key, **value} for key, value in sorted(state.refunds.items())],
        "tickets": [{"id": key, **value} for key, value in sorted(state.tickets.items())],
    }


def facts_from_plain(facts: dict) -> SessionState:
    def unpack(items):
        return {item["id"]: {k: v for k, v in item.items() if k != "id"} for item in items}
    return SessionState(facts.get("customer_id"), unpack(facts.get("orders", [])),
                        unpack(facts.get("refunds", [])), unpack(facts.get("tickets", [])))
