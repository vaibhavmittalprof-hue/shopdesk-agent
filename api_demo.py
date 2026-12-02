"""
Talk to the running ShopDesk server from the keyboard (standard library only).

    python api_demo.py chat cust2            sign in as a customer and chat; answer yes/no when you are asked to confirm a refund
    python api_demo.py chat cust2 --stream   the same, showing progress while the agent works
    python api_demo.py staff anna            sign in as staff: see the refunds waiting for approval and approve or decline them

The server must be running (python -m shopdesk.api). Add  --url http://127.0.0.1:8000  if it is somewhere else.
"""
import argparse
import getpass
import json
import sys
import urllib.error
import urllib.request


def request(url, path, body=None, token=None, method=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url + path, data=data, method=method or ("POST" if body is not None else "GET"),
                                 headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def sign_in(url, username, password):
    status, body = request(url, "/login", {"username": username, "password": password})
    if status != 200:
        raise SystemExit(f"Could not sign in: {body.get('error', {}).get('message', status)}")
    return body["access_token"], body["role"]


def stream_chat(url, token, message, conversation_id, say):
    """POST /chat/stream and show progress; returns the final answer (the 'done' event) or None."""
    body = {"message": message, **({"conversation_id": conversation_id} if conversation_id else {})}
    req = urllib.request.Request(url + "/chat/stream", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    try:
        response = urllib.request.urlopen(req, timeout=120)
    except urllib.error.HTTPError as exc:
        say(f"[error {exc.code}] {json.loads(exc.read() or b'{}').get('error', {}).get('message', '')}")
        return None
    name = None
    with response:
        for raw in response:
            line = raw.decode().rstrip("\n")
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if name == "tool":
                    say(f"  ... used {data['name']}")
                elif name == "thinking":
                    say("  ... thinking")
                elif name == "approval":
                    say("  ... needs your confirmation")
                elif name == "done":
                    return data
                elif name == "error":
                    say(f"[error {data.get('status')}] {data.get('message')}")
                    return None
    return None


def chat_loop(url, token, stream=False, ask=input, say=print):
    conversation_id = None
    while True:
        message = ask("you> ").strip()
        if message in ("", "quit", "exit"):
            return
        if stream:
            answer = stream_chat(url, token, message, conversation_id, say)
        else:
            status, answer = request(url, "/chat", {"message": message, **({"conversation_id": conversation_id} if conversation_id else {})}, token)
            if status != 200:
                say(f"[error {status}] {answer.get('error', {}).get('message', '')}")
                answer = None
        if not answer:
            continue
        conversation_id = answer["conversation_id"]
        while answer["status"] == "awaiting_customer":
            shown = answer["approval"]
            yes = ask(f"CONFIRM: {shown['text']}  [yes/no] ").strip().lower() in ("y", "yes")
            status, answer = request(url, f"/conversations/{conversation_id}/confirm",
                                     {"approved": yes, "order_id": shown["order_id"], "amount_cents": shown["amount_cents"]}, token)
            if status != 200:
                say(f"[error {status}] {answer.get('error', {}).get('message', '')}")
                break
        else:
            say(f"agent> {answer['text']}")


def staff_loop(url, token, ask=input, say=print):
    while True:
        status, body = request(url, "/approvals/pending", token=token)
        queue = body.get("approvals", []) if status == 200 else []
        if not queue:
            say("Nothing is waiting for approval.")
            if ask("Check again? [enter = yes, q = quit] ").strip().lower() == "q":
                return
            continue
        for item in queue:
            say(f"\n#{item['approval_id']}  customer {item['customer_id']}  order {item['order_id']}  ${item['amount_cents'] / 100:.2f}\n{item['text']}")
            choice = ask("approve / decline / skip? ").strip().lower()
            if choice in ("approve", "a", "decline", "d"):
                approved = choice in ("approve", "a")
                status, result = request(url, f"/approvals/{item['approval_id']}/decision",
                                         {"approved": approved, "order_id": item["order_id"], "amount_cents": item["amount_cents"]}, token)
                say(f"-> {result.get('decision') or result.get('error', {}).get('message')}")
        if ask("Check again? [enter = yes, q = quit] ").strip().lower() == "q":
            return


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("chat", "staff"))
    parser.add_argument("username")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args(argv)
    token, role = sign_in(args.url, args.username, getpass.getpass("Password: "))
    if (args.mode == "chat") != (role == "customer"):
        sys.exit(f"'{args.username}' is a {role} user, so use the '{'staff' if role == 'staff' else 'chat'}' mode.")
    (chat_loop(args.url, token, args.stream) if args.mode == "chat" else staff_loop(args.url, token))


if __name__ == "__main__":
    main()
