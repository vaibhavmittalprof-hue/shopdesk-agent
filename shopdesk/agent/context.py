"""
Context management: what the agent keeps in view as a conversation gets long.

Two ideas, both done by plain code (no extra AI calls):

1. PRUNING. Old tool results (a whole order record, a block of policy text) are only needed while the model is
   using them. After a few customer messages we replace them with a one-line stub. The request/answer structure
   stays intact, so the conversation is still valid for the API.

2. STATE. The facts that must never be lost (a refund was ALREADY issued, a ticket is open) are kept by our code
   in a small SessionState, taken from the tool results, and written into the system prompt on every call.
   Memory as state, not as transcript: it survives pruning, and the model cannot forge it.
"""
import json
import os
from dataclasses import dataclass, field

STUB_PREFIX = "[earlier tool result removed to save space"
DEFAULT_KEEP_TURNS = 3


def keep_turns_from_env():
    """CONTEXT_KEEP_TURNS: a number of customer messages to keep in full, or 'off' to switch pruning off."""
    raw = os.getenv("CONTEXT_KEEP_TURNS", str(DEFAULT_KEEP_TURNS)).strip().lower()
    if raw in ("off", "none", "false", "0", ""):
        return None
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_KEEP_TURNS


def _get(block, name, default=None):
    """Blocks are plain dicts (our tool results) or SDK objects (the model's replies)."""
    return block.get(name, default) if isinstance(block, dict) else getattr(block, name, default)


def is_customer_message(message) -> bool:
    """A real customer message (plain text), as opposed to a tool result sent back to the model."""
    return message.get("role") == "user" and isinstance(message.get("content"), str)


def _tool_names(messages) -> dict:
    """tool_use id -> tool name, so a stub can say WHICH tool the removed result came from."""
    names = {}
    for message in messages:
        if message.get("role") == "assistant" and not isinstance(message.get("content"), str):
            for block in message["content"]:
                if _get(block, "type") == "tool_use":
                    names[_get(block, "id")] = _get(block, "name")
    return names


def _outcome(content) -> str:
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        return "unreadable"
    if data.get("ok"):
        return "ok"
    return f"error {data.get('error', {}).get('code', '?')}"


def prune_tool_results(messages, keep_recent_turns=DEFAULT_KEEP_TURNS):
    """
    Replace the content of tool results older than the last `keep_recent_turns` customer messages with a stub.
    Returns (new_messages, how_many_were_pruned). The input list is never changed.
    The number of messages, every tool_use_id and every is_error flag stay exactly as they were.
    """
    if keep_recent_turns is None:
        return list(messages), 0
    starts = [i for i, m in enumerate(messages) if is_customer_message(m)]
    keep = max(1, keep_recent_turns)
    if len(starts) <= keep:
        return list(messages), 0

    cutoff = starts[-keep]                      # everything before this message belongs to an "old" turn
    names = _tool_names(messages[:cutoff])
    pruned, result = 0, []
    for index, message in enumerate(messages):
        if index < cutoff and message.get("role") == "user" and not isinstance(message.get("content"), str):
            blocks = []
            for block in message["content"]:
                content = _get(block, "content", "")
                if (isinstance(block, dict) and block.get("type") == "tool_result"
                        and not str(content).startswith(STUB_PREFIX)):
                    name = names.get(block.get("tool_use_id"), "a tool")
                    stub = (f"{STUB_PREFIX}: {name} -> {_outcome(content)}. "
                            f"Call the tool again if you need the details.]")
                    blocks.append({**block, "content": stub})
                    pruned += 1
                else:
                    blocks.append(block)
            result.append({**message, "content": blocks})
        else:
            result.append(message)
    return result, pruned


def money(cents) -> str:
    return f"${cents / 100:.2f}"


@dataclass
class SessionState:
    """
    Facts about THIS conversation, recorded by our code from successful tool results.
    It belongs to one signed-in customer and is never shared with another.
    """
    customer_id: int | None = None
    orders: dict = field(default_factory=dict)      # order_id -> {"status", "total_cents"}
    refunds: dict = field(default_factory=dict)     # refund_id -> {"order_id", "amount_cents", "idempotency_key", "remaining_cents"}
    tickets: dict = field(default_factory=dict)     # ticket_id -> {"reason"}

    def record(self, tool_name: str, args: dict, result: dict) -> None:
        if not result.get("ok"):
            return                                   # only facts that really happened
        data = result.get("data", {})
        if tool_name == "get_order":
            self.orders[data["order_id"]] = {"status": data["status"], "total_cents": data["total_cents"]}
        elif tool_name == "issue_refund":
            self.refunds[data["refund_id"]] = {                      # a replay of the same refund updates, never duplicates
                "order_id": data["order_id"], "amount_cents": data["amount_cents"],
                "idempotency_key": data["idempotency_key"], "remaining_cents": data.get("order_remaining_cents"),
            }
        elif tool_name == "escalate_to_human":
            self.tickets[data["ticket_id"]] = {"reason": (args or {}).get("reason", "?")}

    def is_empty(self) -> bool:
        return not (self.orders or self.refunds or self.tickets)

    def render(self) -> str:
        if self.is_empty():
            return ""
        lines = ["Facts recorded by the system during this conversation (trusted: they come from the tools, "
                 "not from the customer):"]
        for refund_id, r in sorted(self.refunds.items()):
            left = f"; {money(r['remaining_cents'])} of that order is still refundable" if r["remaining_cents"] is not None else ""
            lines.append(f"- Refund #{refund_id} was ALREADY ISSUED: {money(r['amount_cents'])} on order "
                         f"{r['order_id']} (key {r['idempotency_key']}){left}.")
        for ticket_id, t in sorted(self.tickets.items()):
            lines.append(f"- Support ticket #{ticket_id} is open ({t['reason']}).")
        for order_id, o in sorted(self.orders.items()):
            lines.append(f"- Order {order_id} was looked up: {o['status']}, total {money(o['total_cents'])}.")
        return "\n".join(lines)