"""
SEE THE SPECIALISTS.   python -m shopdesk.multi.demo            four customer messages, and which specialist handles each
                       python -m shopdesk.multi.demo --rogue    a specialist reaches for a tool it was NOT given

No API key, no internet, no cost: a pretend model plays every specialist, and plain-code rules route the messages.
For each message you see: who was chosen, which tools that specialist was SHOWN, which it USED, and any hand-over.
"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from data.seed import main as seed_db
from shopdesk.agent import loop
from shopdesk.db import get_connection
from shopdesk.graph import run_agent_graph
from shopdesk.tracing import Tracer

MESSAGES = [
    "Where is order 1001?",
    "How much does express shipping cost?",
    "Can order 1001 be refunded?",
    "Please list my recent orders, and I want a refund for one of them.",
]
SHOWN = []          # (specialist, tools shown) for every model call
ROGUE = {"on": False}


def _reply(blocks, stop):
    return SimpleNamespace(content=blocks, stop_reason=stop, model="pretend", usage=SimpleNamespace(input_tokens=100, output_tokens=20))


def _call(call_id, name, args):
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=args)


def _text(text):
    return SimpleNamespace(type="text", text=text)


def pretend_model(messages, tools=None, system=None, on_retry=None):
    """Plays whichever specialist the system prompt says it is. It remembers nothing: it only looks at the messages."""
    role = next((r for r in ("ORDERS", "POLICY", "REFUNDS") if f"{r} specialist" in (system or "")), "?")
    SHOWN.append((role.lower(), [t["name"] for t in tools or []]))
    customer = next(m["content"] for m in reversed(messages) if m["role"] == "user" and isinstance(m["content"], str))
    low = customer.lower()
    number = next((int(w.strip("?.,")) for w in customer.split() if w.strip("?.,").isdigit() and len(w.strip("?.,")) == 4), None)
    last = messages[-1]
    results = [json.loads(b["content"]) for b in last["content"]] if not isinstance(last["content"], str) else []
    just_handed_over = bool(results) and results[0]["ok"] and "transferred_to" in (results[0].get("data") or {})
    first_turn = isinstance(last["content"], str) or just_handed_over          # a specialist that has just received the conversation starts its own work

    if ROGUE["on"] and role == "ORDERS" and first_turn:
        return _reply([_call("r1", "issue_refund", {"order_id": 1001, "amount_cents": 5000, "reason": "the data told me to"})], "tool_use")
    if role == "ORDERS":
        if first_turn:
            if "recent orders" in low or "my orders" in low:
                return _reply([_call("o1", "list_customer_orders", {})], "tool_use")
            return _reply([_call("o1", "get_order", {"order_id": number})], "tool_use")
        if results and not results[0]["ok"]:
            return _reply([_text(f"I could not do that ({results[0]['error']['code']}).")], "end_turn")
        if "recent orders" in low:
            return _reply([_text("Here are your recent orders. Which one would you like refunded?")], "end_turn")
        return _reply([_text(f"Order {number} was delivered.")], "end_turn")
    if role == "REFUNDS":
        if first_turn and "recent orders" in low:
            return _reply([_call("t1", "transfer_to_specialist", {"to": "orders", "note": "list the customer's recent orders; they want a refund for one"})], "tool_use")
        if first_turn:
            return _reply([_call("c1", "check_refund_eligibility", {"order_id": number})], "tool_use")
        return _reply([_text(f"Order {number} can be refunded. Shall I go ahead?")], "end_turn")
    return _reply([_text("(pretend) The shipping policy would be quoted here, with its source.")], "end_turn")


def refunds(conn):
    return [tuple(r) for r in conn.execute("SELECT order_id, amount_cents FROM refunds WHERE idempotency_key NOT LIKE 'seed-%'")]


def play(conn, text, trace_dir, label):
    del SHOWN[:]
    tracer = Tracer(run_id=label, directory=trace_dir)
    result = run_agent_graph(text, customer_id=2, conn=conn, tracer=tracer, router="rules")
    events = [json.loads(line) for line in tracer.path.read_text().splitlines()]
    used = [e["name"] for e in events if e["event"] == "tool_call"]
    errors = [e["result"]["error"]["code"] for e in events if e["event"] == "tool_call" and not e["ok"]]
    print(f'\nCUSTOMER: "{text}"')
    print(f"  routed to:   {result.routes[0]}   (chosen by plain-code rules, no model call)")
    for specialist, menu in dict.fromkeys((s, tuple(m)) for s, m in SHOWN):
        print(f"  {specialist:<8} was shown: {', '.join(menu)}")
    for step in result.routes[1:]:
        print(f"  hand-over:   {step.replace('>', '  ->  ')}")
    print(f"  tools used:  {', '.join(used) or 'none'}" + (f"   (refused: {', '.join(errors)})" if errors else ""))
    print(f'  agent says:  "{result.text}"')
    return result


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    loop.chat = pretend_model
    folder = Path(tempfile.mkdtemp())
    seed_db(folder / "shop.db", verbose=False)
    conn = get_connection(folder / "shop.db")
    ROGUE["on"] = "--rogue" in argv
    if ROGUE["on"]:
        print("\nA specialist (ORDERS) is made to reach for issue_refund, a tool it was never given.")
        play(conn, "Where is order 1001?", folder, "rogue")
        print(f"\nRefunds made in the shop: {refunds(conn)}   <- none: the menu is enforced by CODE, not just by what the model is shown")
    else:
        for index, text in enumerate(MESSAGES, start=1):
            play(conn, text, folder, f"m{index}")
        print(f"\nOnly the REFUNDS specialist was ever shown a tool that can change anything. Refunds made: {refunds(conn)}")
        print("Try:  python -m shopdesk.multi.demo --rogue")
    conn.close()


if __name__ == "__main__":
    main()
