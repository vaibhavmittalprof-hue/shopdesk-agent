"""
Context management: what the agent keeps in view as a conversation gets long.

Four ideas, all done by plain code (no extra AI calls):

1. PRUNING. Old tool results (a whole order record, a block of policy text) are only needed while the model is
   using them. After a few customer messages we replace them with a one-line stub. The request/answer structure
   stays intact, so the conversation is still valid for the API.

2. COMPACTION. When the conversation outgrows a token budget, everything older than the last few customer
   messages is replaced by ONE note: the customer's own words, verbatim and in order, plus a count of the tools
   used. The customer's words are short and are the only thing that must never be paraphrased (a constraint they
   set early stays visible); the assistant's old answers and tool output are the bulk, and the facts that matter
   from them live in the SessionState. No AI summarizer: nothing to hallucinate, nothing extra to pay for.

3. TRUNCATION. A single tool result larger than a limit is cut, with a note saying how much was removed.

4. STATE. The facts that must never be lost (a refund was ALREADY issued, a ticket is open) are kept by our code
   in a small SessionState, taken from the tool results, and written into the system prompt on every call.
   Memory as state, not as transcript: it survives pruning, and the model cannot forge it.
"""
import json
import os
from dataclasses import dataclass, field

STUB_PREFIX = "[earlier tool result removed to save space"
NOTE_PREFIX = "[Earlier conversation, compacted by the system to save space]"
DEFAULT_KEEP_TURNS = 3
DEFAULT_COMPACT_TOKENS = 2500        # compact once the conversation (not counting the fixed prompt) is bigger than this
DEFAULT_MAX_TOOL_CHARS = 6000        # no single tool result is allowed to be longer than this
PER_MESSAGE_OVERHEAD = 8             # tokens the chat format adds to every message (measured: +42 per turn really, +29 by characters)
MAX_WORDS_CHARS = 1000               # of ONE old customer message, the note keeps at most this many characters


def keep_turns_from_env():
    """CONTEXT_KEEP_TURNS: a number of customer messages to keep in full, or 'off' to switch pruning off."""
    raw = os.getenv("CONTEXT_KEEP_TURNS", str(DEFAULT_KEEP_TURNS)).strip().lower()
    if raw in ("off", "none", "false", "0", ""):
        return None
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_KEEP_TURNS


def _number_from_env(name, default, minimum):
    """A positive whole number from the environment, or None when it is set to off."""
    raw = os.getenv(name, str(default)).strip().lower()
    if raw in ("off", "none", "false", "0", ""):
        return None
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def compact_tokens_from_env():
    """CONTEXT_COMPACT_TOKENS: compact once the conversation passes this many (estimated) tokens, or 'off'."""
    return _number_from_env("CONTEXT_COMPACT_TOKENS", DEFAULT_COMPACT_TOKENS, 1)


def max_tool_chars_from_env():
    """MAX_TOOL_RESULT_CHARS: the longest a single tool result may be, or 'off'."""
    return _number_from_env("MAX_TOOL_RESULT_CHARS", DEFAULT_MAX_TOOL_CHARS, 200)


def _get(block, name, default=None):
    """Blocks are plain dicts (our tool results) or SDK objects (the model's replies)."""
    return block.get(name, default) if isinstance(block, dict) else getattr(block, name, default)


def is_customer_message(message) -> bool:
    """A real customer message (plain text), as opposed to a tool result sent back to the model or our own note."""
    content = message.get("content")
    return message.get("role") == "user" and isinstance(content, str) and not content.startswith(NOTE_PREFIX)


def _tool_names(messages) -> dict:
    """tool_use id -> tool name, so a stub can say WHICH tool the removed result came from."""
    names = {}
    for message in messages:
        if message.get("role") == "assistant" and not isinstance(message.get("content"), str):
            for block in message["content"]:
                if _get(block, "type") == "tool_use":
                    names[_get(block, "id")] = _get(block, "name")
    return names


def _outcome(content, is_error=False) -> str:
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        return "error" if is_error else "ok (long, was truncated)"       # a truncated result is no longer valid JSON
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
                    stub = (f"{STUB_PREFIX}: {name} -> {_outcome(content, block.get('is_error'))}. "
                            f"Call the tool again if you need the details.]")
                    blocks.append({**block, "content": stub})
                    pruned += 1
                else:
                    blocks.append(block)
            result.append({**message, "content": blocks})
        else:
            result.append(message)
    return result, pruned


def estimate_tokens(messages, system="") -> int:
    """
    A rough size of a conversation in tokens: about 4 characters per token, plus a little for every message (the chat
    format adds role markers). Calibrated on a real run, where counting characters alone said 585 tokens for a chat
    that really was 878, so a compaction trigger of 700 never fired. Good enough to decide WHEN to compact.
    """
    chars = len(system or "")
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            chars += len(content)
            continue
        for block in content:
            kind = _get(block, "type")
            if kind == "text":
                chars += len(_get(block, "text", "") or "")
            elif kind == "tool_use":
                chars += len(str(_get(block, "name", ""))) + len(json.dumps(_get(block, "input", {}), default=str))
            elif kind == "tool_result":
                chars += len(str(_get(block, "content", "")))
    return chars // 4 + PER_MESSAGE_OVERHEAD * len(messages)


def truncate_tool_content(content: str, limit):
    """Cut a tool result that is longer than `limit` characters. Returns (content, was_truncated)."""
    if limit is None or len(content) <= limit:
        return content, False
    return f"{content[:limit]}... [truncated {len(content) - limit} characters]", True


TOOLS_LINE = "Tool use so far (JSON): "
WORDS_LINE = "The customer's own words so far, oldest first (a JSON list):"


def _render_note(customer_words, tool_counts) -> str:
    return (f"{NOTE_PREFIX}\n"
            f"{WORDS_LINE}\n"
            f"{json.dumps(customer_words, ensure_ascii=False)}\n"
            f"{TOOLS_LINE}{json.dumps(tool_counts, sort_keys=True)}\n"
            "Anything the assistant changed (refunds, tickets) is in the recorded facts in the system instructions. "
            "The most recent messages follow in full.")


def _read_note(content):
    """Take a note we wrote earlier apart again: (the customer's words, the tool counts). Never raises."""
    words, counts = [], {}
    lines = content.splitlines()
    try:
        for index, line in enumerate(lines):
            if line == WORDS_LINE and index + 1 < len(lines):
                words = [str(w) for w in json.loads(lines[index + 1])]
            elif line.startswith(TOOLS_LINE):
                counts = {str(k): int(v) for k, v in json.loads(line[len(TOOLS_LINE):]).items()}
    except (ValueError, TypeError, AttributeError):
        return [], {}
    return words, counts


def _shorten(text: str) -> str:
    """A customer who pastes a huge message must not make the note huge too."""
    if len(text) <= MAX_WORDS_CHARS:
        return text
    return f"{text[:MAX_WORDS_CHARS]}... [cut: {len(text) - MAX_WORDS_CHARS} more characters]"


def compact_old_turns(messages, keep_recent_turns=DEFAULT_KEEP_TURNS, trigger_tokens=DEFAULT_COMPACT_TOKENS):
    """
    Once the conversation is bigger than trigger_tokens, replace everything older than the last `keep_recent_turns`
    customer messages with ONE note (see the module docstring). Running it again on a longer conversation folds the
    earlier note into the new one, so there is never more than one note.
    Returns (new_messages, how many customer messages were newly folded into the note). The input is never changed.
    """
    if keep_recent_turns is None or trigger_tokens is None:
        return list(messages), 0
    starts = [i for i, m in enumerate(messages) if is_customer_message(m)]
    keep = max(1, keep_recent_turns)
    if len(starts) <= keep or estimate_tokens(messages) <= trigger_tokens:
        return list(messages), 0

    cutoff = starts[-keep]
    words, counts, folded = [], {}, 0
    for message in messages[:cutoff]:
        content = message.get("content")
        if is_customer_message(message):
            words.append(_shorten(content))
            folded += 1
        elif message.get("role") == "user" and isinstance(content, str):          # a note from an earlier compaction
            earlier_words, earlier_counts = _read_note(content)
            words.extend(earlier_words)
            for name, count in earlier_counts.items():
                counts[name] = counts.get(name, 0) + count
        elif message.get("role") == "assistant" and not isinstance(content, str):
            for block in content:
                if _get(block, "type") == "tool_use":
                    name = str(_get(block, "name", "a tool"))
                    counts[name] = counts.get(name, 0) + 1
    note = {"role": "user", "content": _render_note(words, counts)}
    return [note] + list(messages[cutoff:]), folded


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
                         f"{r['order_id']}{left}.")
        for ticket_id, t in sorted(self.tickets.items()):
            lines.append(f"- Support ticket #{ticket_id} is open ({t['reason']}).")
        for order_id, o in sorted(self.orders.items()):
            lines.append(f"- Order {order_id} was looked up: {o['status']}, total {money(o['total_cents'])}.")
        return "\n".join(lines)
