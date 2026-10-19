"""
Show, WITHOUT any model and without spending anything, how the size of each model call grows (or doesn't)
as a conversation gets longer.

    python -m evals.context_simulation              # 40 customer messages
    python -m evals.context_simulation --turns 60

A pretend model answers every customer message with one tool call and a short reply, and pretend tools return results
of fixed sizes close to the real ones (so the numbers are the same on every computer). The real agent loop runs with
three settings:
    1. no management      (every message and every tool result is re-sent each time)
    2. pruning only       (old tool results become one-line stubs)
    3. pruning + compaction (old turns become one note with the customer's own words)
Sizes are ESTIMATES (about 4 characters per token). The shape is what matters, and a real run's traces can confirm it
with python -m evals.context_growth.
"""
import json
import sys
from types import SimpleNamespace

from shopdesk.agent import loop
from shopdesk.agent.context import estimate_tokens, is_customer_message
from shopdesk.agent.prompts import build_system_prompt
from shopdesk.tools.registry import TOOL_SPECS

QUESTIONS = [
    "How long does standard shipping take?", "Where is order 1001?", "What is the warranty on electronics?",
    "Can you list my recent orders?", "Do you ship internationally?", "Could order 1001 be refunded?",
    "How long do refunds take?", "What happens if my package never arrives?", "What does express shipping cost?",
    "Is a gift card refundable?", "Can I change my delivery address?", "Who decides a defect claim?",
]
TOOL_CYCLE = [
    ("search_policy", {"query": "how long do refunds take", "max_results": 5}),
    ("get_order", {"order_id": 1001}),
    ("list_customer_orders", {"limit": 10}),
    ("check_refund_eligibility", {"order_id": 1001}),
]
# How big a real result of each tool is, in characters (measured on typical results).
RESULT_CHARS = {"search_policy": 1500, "get_order": 500, "list_customer_orders": 700, "check_refund_eligibility": 450}


def pretend_tool(name, args, conn=None, session=None):
    """A stand-in for the real tool: valid-looking data padded to a realistic size."""
    padding = "x" * RESULT_CHARS[name]
    if name == "get_order":
        data = {"order_id": 1001, "status": "delivered", "total_cents": 5000, "padding": padding}
    else:
        data = {"padding": padding}
    return {"ok": True, "data": data}


REPLY = ("Here is what I found for you. " * 10).strip()      # about 300 characters, like a short real answer

CONFIGS = [                    # name, keep_recent_turns, compact_tokens
    ("no management", None, None),
    ("pruning only", 3, None),
    ("pruning + compaction", 3, 2500),
]


def fixed_part_tokens() -> int:
    """The prompt and the tool menu, which are re-sent on every call whatever we do."""
    return (len(build_system_prompt(2)) + len(json.dumps(TOOL_SPECS))) // 4


def simulate(turns, keep_recent_turns, compact_tokens):
    """Returns the estimated total input tokens of the FIRST model call of each customer message."""
    sizes, counter = [], {"turn": 0}

    def fake_chat(messages, tools=None, system=None, on_retry=None):
        total = estimate_tokens(messages, system) + len(json.dumps(TOOL_SPECS)) // 4
        last = messages[-1]
        if is_customer_message(last):                         # a new customer message: use a tool
            sizes.append(total)
            name, args = TOOL_CYCLE[counter["turn"] % len(TOOL_CYCLE)]
            counter["turn"] += 1
            block = SimpleNamespace(type="tool_use", id=f"sim{counter['turn']}", name=name, input=args)
            return SimpleNamespace(content=[block], stop_reason="tool_use", model="simulation",
                                   usage=SimpleNamespace(input_tokens=total, output_tokens=40))
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=REPLY)], stop_reason="end_turn",
                               model="simulation", usage=SimpleNamespace(input_tokens=total, output_tokens=75))

    real_chat, real_tool = loop.chat, loop.run_tool
    loop.chat, loop.run_tool = fake_chat, pretend_tool
    try:
        history, state = [], None
        for turn in range(turns):
            result = loop.run_agent(QUESTIONS[turn % len(QUESTIONS)], history=history, customer_id=2,
                                    state=state, keep_recent_turns=keep_recent_turns, compact_tokens=compact_tokens)
            history, state = result.messages, result.state
    finally:
        loop.chat, loop.run_tool = real_chat, real_tool
    return sizes


def main():
    turns = int(sys.argv[sys.argv.index("--turns") + 1]) if "--turns" in sys.argv else 40
    runs = {name: simulate(turns, keep, compact) for name, keep, compact in CONFIGS}
    names = list(runs)

    print(f"Estimated input tokens of the first model call for each customer message "
          f"(the fixed prompt and tool menu, about {fixed_part_tokens()} tokens, is included)\n")
    print(f"{'message':>8}" + "".join(f"{n:>24}" for n in names))
    for turn in sorted({1, *range(5, turns + 1, 5), turns}):
        print(f"{turn:>8}" + "".join(f"{runs[n][turn - 1]:>24,}" for n in names))

    first, last = {n: runs[n][0] for n in names}, {n: runs[n][-1] for n in names}
    print()
    for n in names:
        print(f"  {n:<24} first {first[n]:>6,} -> last {last[n]:>6,}   (x{last[n] / first[n]:.1f})")
    saved = 1 - last[names[2]] / last[names[0]]
    print(f"\n  At message {turns}, pruning + compaction sends {saved:.0%} fewer tokens than no management.")
    print(f"  Over all {turns} messages: {sum(runs[names[0]]):,} tokens unmanaged vs {sum(runs[names[2]]):,} managed.")

    width, top = 50, max(last.values())
    print("\n  Size of the call at the last message (each # is about the same number of tokens):")
    for n in names:
        print(f"  {n:<24} {'#' * max(1, round(last[n] / top * width))}")


if __name__ == "__main__":
    main()
