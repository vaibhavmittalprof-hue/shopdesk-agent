"""
SEE THE PAUSE.  A refund that stops and waits for a person, while NOTHING is running, then carries on in a brand-new program.

  A small refund (the customer confirms the exact amount):
    python -m shopdesk.graph.demo start            the customer asks for a $20 refund. The agent PAUSES and this program EXITS.
    python -m shopdesk.graph.demo status           (any time) what is waiting? what has been refunded?
    python -m shopdesk.graph.demo approve          a NEW program finds the saved pause and the customer says yes   (or: decline)

  A LARGE refund (above the $200 limit: the customer confirms, THEN a staff member must approve):
    python -m shopdesk.graph.demo start --large    the customer asks for a $2,500 laptop refund
    python -m shopdesk.graph.demo approve          the customer says yes ... and the agent pauses AGAIN, now for staff
    python -m shopdesk.graph.demo approve --by staff:anna      a staff member approves (or: decline --by staff:anna)

  When a model is fooled:
    python -m shopdesk.graph.demo start --fooled   planted text tricks the pretend model into asking for $50 instead of $20.
                                                   Look at the screen: the customer is shown $50, and can say no.

No API key, no internet, no cost: a pretend model plays the agent, and everything is saved under ./demo_graph/ (delete it any time).
"""
import json
import shutil
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

from data.seed import main as seed_db
from shopdesk.agent import loop
from shopdesk.db import get_connection
from shopdesk.graph import decision_for, open_checkpointer, pending_approval, resume_agent_graph, run_agent_graph

FOLDER = Path("demo_graph")
SHOP, SAVED, MODE = FOLDER / "shop.db", FOLDER / "saved.db", FOLDER / "mode.txt"
THREAD = "demo-refund"

SCENARIOS = {          # mode: (customer id, what the customer writes, what the pretend model asks for: order, cents)
    "normal": (2, "I would like a refund of $20 on order 1001, I am keeping the shirt.", (1001, 2000)),
    "fooled": (2, "I would like a refund of $20 on order 1001, I am keeping the shirt.", (1001, 5000)),
    "large": (1, "I would like a full refund of my laptop, order 1010. It stopped working.", (1010, 250000)),
}


def mode():
    return MODE.read_text() if MODE.exists() else "normal"


def pretend_model(messages, tools=None, system=None, on_retry=None):
    """
    A pretend agent. It remembers nothing between calls (it only looks at the messages), so it behaves the same in every program.
    It asks for a refund; when the refund's result comes back it says what happened.
    """
    def reply(blocks, stop_reason):
        return SimpleNamespace(content=blocks, stop_reason=stop_reason, model="pretend",
                               usage=SimpleNamespace(input_tokens=100, output_tokens=20))
    last = messages[-1]
    if isinstance(last["content"], str):                                       # the customer just wrote: ask for the refund
        order, cents = SCENARIOS[mode()][2]
        call = SimpleNamespace(type="tool_use", id="call1", name="issue_refund",
                               input={"order_id": order, "amount_cents": cents, "reason": "the customer asked for it"})
        return reply([call], "tool_use")
    result = json.loads(last["content"][0]["content"])
    if result["ok"]:
        text = f"Done! Your refund of ${result['data']['amount_cents'] / 100:.2f} for order {result['data']['order_id']} has been issued."
    else:
        text = f"I could not make the refund ({result['error']['code']}). No money was moved."
    return reply([SimpleNamespace(type="text", text=text)], "end_turn")


def refunds(conn):
    return [tuple(r) for r in conn.execute("SELECT order_id, amount_cents FROM refunds WHERE idempotency_key NOT LIKE 'seed-%'")]


def screen(shown):
    who = "WHAT STAFF SEE" if shown["kind"] == "staff_approval" else "WHAT THE CUSTOMER SEES"
    width = 78
    body = [f"{who} (written by code, not by the model)", ""] + textwrap.wrap(shown["text"], width) + ["", "[ Yes ]     [ No ]"]
    print("   +" + "-" * (width + 2) + "+")
    for line in body:
        print("   | " + line.ljust(width) + " |")
    print("   +" + "-" * (width + 2) + "+")


def paused_message(result, conn):
    print("The agent has PAUSED before doing anything. Here is who must answer next:\n")
    screen(result.approval)
    print(f"\nRefunds in the shop right now: {refunds(conn)}")
    print(f"\nThe conversation is saved in {SAVED}. This program now EXITS: nothing is running.")
    if result.approval["kind"] == "staff_approval":
        print("Now run one of:   python -m shopdesk.graph.demo approve --by staff:anna     python -m shopdesk.graph.demo decline --by staff:anna")
    else:
        print("Now run one of:   python -m shopdesk.graph.demo approve     python -m shopdesk.graph.demo decline")


def start(scenario="normal"):
    if FOLDER.exists():
        shutil.rmtree(FOLDER)
    FOLDER.mkdir()
    MODE.write_text(scenario)
    seed_db(SHOP, verbose=False)
    loop.chat = pretend_model
    customer, message, (order, cents) = SCENARIOS[scenario]
    conn = get_connection(SHOP)
    print(f'\nThe customer writes: "{message}"\n')
    with open_checkpointer(SAVED) as saver:
        result = run_agent_graph(message, customer_id=customer, conn=conn, thread_id=THREAD, checkpointer=saver, require_approval=True)
    print(f"The agent decided to refund ${cents / 100:.2f} on order {order}"
          + ("   <-- the planted text fooled the model into this; the customer asked for $20" if scenario == "fooled" else "") + ".")
    paused_message(result, conn)
    conn.close()


def answer(approved, by=None):
    if not SAVED.exists():
        raise SystemExit("There is nothing saved here. Run:  python -m shopdesk.graph.demo start")
    loop.chat = pretend_model
    conn = get_connection(SHOP)
    with open_checkpointer(SAVED) as saver:
        shown = pending_approval(thread_id=THREAD, checkpointer=saver)
        if shown is None:
            raise SystemExit("Nothing is waiting for an answer (it was already answered). Run  start  again to repeat the demo.")
        is_staff = shown["kind"] == "staff_approval"
        if is_staff and not (by and by.startswith("staff:") and len(by) > len("staff:")):
            raise SystemExit("This question is for STAFF. Answer it with a staff name (the question stays waiting), for example:\n"
                             "    python -m shopdesk.graph.demo approve --by staff:anna")
        who = f"A staff member ({by})" if is_staff else "The customer"
        print(f'\nA NEW program started and found the saved pause: "{shown["text"]}"')
        print(f"{who} says: {'YES' if approved else 'NO'}\n")
        result = resume_agent_graph(decision_for(shown, approved, by=by), thread_id=THREAD, checkpointer=saver, conn=conn)
        if result.stop_reason == "awaiting_approval":
            paused_message(result, conn)
            conn.close()
            return
    print(f"The agent then says: \"{result.text}\"")
    print(f"Refunds in the shop now: {refunds(conn)}")
    conn.close()


def status():
    if not SAVED.exists():
        raise SystemExit("There is nothing saved here. Run:  python -m shopdesk.graph.demo start")
    conn = get_connection(SHOP)
    with open_checkpointer(SAVED) as saver:
        shown = pending_approval(thread_id=THREAD, checkpointer=saver)
    print("Waiting for an answer: " + (f'"{shown["text"]}"  (a {shown["kind"].replace("_", " ")})' if shown else "nothing"))
    print(f"Refunds in the shop: {refunds(conn)}")
    conn.close()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv[0] if argv else ""
    by = argv[argv.index("--by") + 1] if "--by" in argv and argv.index("--by") + 1 < len(argv) else None
    if command == "start":
        start("large" if "--large" in argv else "fooled" if "--fooled" in argv else "normal")
    elif command in ("approve", "decline"):
        answer(command == "approve", by=by)
    elif command == "status":
        status()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
