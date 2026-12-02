"""
A light load test of the REAL server (a real uvicorn on a real port, many clients at once) with a FAKE model, so it costs nothing.

    python -m shopdesk.api.loadtest                       24 clients x 3 messages, a model that takes 0.15 s per call
    python -m shopdesk.api.loadtest --clients 30 --max-concurrent 2 --delay 0.3

It checks what a load test should check for a server like this:
  * no 5xx errors (the server may say "busy" (503) or "slow down" (429); it may never break);
  * every client gets ITS OWN answers (the fake model echoes the client's message, so mixed-up conversations would show);
  * the shop database ends up consistent (one conversation per client).
A well-behaved client waits Retry-After seconds and tries again, as this one does. What it measures is the SERVER (queueing, slots,
threads, the database), not the model: for the real model's speed use the evals.
"""
import argparse
import json
import socket
import statistics
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace


def fake_model(delay: float):
    """Each customer message: one tool call (list the customer's orders), then an answer that echoes the message back."""
    def chat(messages, tools=None, system=None, on_retry=None):
        time.sleep(delay)
        last = messages[-1]["content"]
        if isinstance(last, list):                                   # the tool's result has come back: answer
            echoed = next((m["content"] for m in reversed(messages[:-1]) if m["role"] == "user" and isinstance(m["content"], str)), "")
            return _reply([SimpleNamespace(type="text", text=f"echo: {echoed}")], "end_turn")
        return _reply([SimpleNamespace(type="tool_use", id=f"t{time.monotonic_ns()}", name="list_customer_orders", input={})], "tool_use")
    return chat


def _reply(blocks, stop_reason):
    return SimpleNamespace(content=blocks, stop_reason=stop_reason, model="fake",
                           usage=SimpleNamespace(input_tokens=500, output_tokens=50))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(url, path, *, body=None, token=None, method="POST"):
    """(status, parsed json, seconds, Retry-After or None)."""
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.loads(response.read() or b"{}"), time.perf_counter() - started, None
    except urllib.error.HTTPError as exc:
        try:
            payload = json.loads(exc.read() or b"{}")
        except ValueError:
            payload = {}
        return exc.code, payload, time.perf_counter() - started, exc.headers.get("Retry-After")


def run(clients=24, turns=3, delay=0.15, max_concurrent=4, queue_wait=2.0, max_tries=6, quiet=False) -> dict:
    import uvicorn

    from data.seed import main as seed_db
    from shopdesk.agent import loop
    from shopdesk.api import Settings, create_app, store, auth
    from shopdesk.db import get_connection

    if not 1 <= clients <= 30:
        raise ValueError("--clients must be between 1 and 30 (the demo shop has 30 customers)")
    original_chat, original_iterations = loop.chat, auth.PBKDF2_ITERATIONS
    loop.chat, auth.PBKDF2_ITERATIONS = fake_model(delay), 1000
    folder = tempfile.TemporaryDirectory()
    try:
        base = Path(folder.name)
        seed_db(base / "shop.db", verbose=False)
        conn = get_connection(base / "shop.db")
        store.init_tables(conn)
        for number in range(1, clients + 1):
            store.create_user(conn, f"load{number}", "customer", f"load-password-{number}", number)
        conn.close()
        settings = Settings(secret="L" * 48, db_path=base / "shop.db", checkpoint_path=base / "saved.db", trace_enabled=False,
                            rate_limit=100000, login_limit=100000, max_concurrent=max_concurrent, queue_wait_seconds=queue_wait,
                            model_check=lambda: {"checked": False})
        port = free_port()
        server = uvicorn.Server(uvicorn.Config(create_app(settings), host="127.0.0.1", port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        while not server.started:
            time.sleep(0.02)
        url = f"http://127.0.0.1:{port}"

        statuses, latencies, problems = {}, [], []
        lock = threading.Lock()

        def record(status, seconds):
            with lock:
                statuses[status] = statuses.get(status, 0) + 1
                if status == 200:
                    latencies.append(seconds)

        def patient(path, **kwargs):
            """Wait Retry-After and try again on 429/503, like a good client."""
            for attempt in range(max_tries):
                status, payload, seconds, retry_after = call(url, path, **kwargs)
                record(status, seconds)
                if status not in (429, 503):
                    return status, payload
                time.sleep(min(float(retry_after or 1), 2.0))
            return status, payload

        def one_client(number):
            status, payload = patient("/login", body={"username": f"load{number}", "password": f"load-password-{number}"})
            if status != 200:
                return f"client {number}: sign-in gave {status}"
            token, conversation_id = payload["access_token"], None
            for turn in range(turns):
                marker = f"client-{number}-message-{turn}"
                body = {"message": marker, **({"conversation_id": conversation_id} if conversation_id else {})}
                status, payload = patient("/chat", body=body, token=token)
                if status != 200:
                    return f"client {number}, message {turn}: gave {status}"
                conversation_id = payload["conversation_id"]
                if payload["text"] != f"echo: {marker}":
                    return f"client {number}, message {turn}: got somebody else's answer: {payload['text']!r}"
            return None

        started = time.perf_counter()
        with ThreadPoolExecutor(clients) as pool:
            problems = [p for p in pool.map(one_client, range(1, clients + 1)) if p]
        elapsed = time.perf_counter() - started
        health = call(url, "/health", method="GET")[0]
        server.should_exit = True
        thread.join(10)

        conn = get_connection(base / "shop.db")
        conversations = conn.execute("SELECT COUNT(*) FROM api_conversations").fetchone()[0]
        conn.close()
    finally:
        loop.chat, auth.PBKDF2_ITERATIONS = original_chat, original_iterations
        try:
            folder.cleanup()
        except OSError:
            pass

    server_errors = sum(count for status, count in statuses.items() if status >= 500 and status != 503)
    latencies.sort()
    pick = lambda q: latencies[min(len(latencies) - 1, int(q * len(latencies)))] if latencies else 0.0
    report = {"clients": clients, "messages_each": turns, "seconds": round(elapsed, 2), "statuses": dict(sorted(statuses.items())),
              "server_errors_5xx_not_503": server_errors, "problems": problems, "conversations_in_db": conversations,
              "p50_s": round(pick(0.5), 3), "p95_s": round(pick(0.95), 3), "max_s": round(latencies[-1], 3) if latencies else 0.0,
              "mean_s": round(statistics.mean(latencies), 3) if latencies else 0.0,
              "requests_per_second": round(sum(statuses.values()) / elapsed, 1), "health_after": health,
              "passed": not problems and server_errors == 0 and conversations == clients and health in (200, 503)}
    if not quiet:
        print(json.dumps(report, indent=2))
        print("\nPASSED: no 5xx errors, every client got its own answers, the database is consistent." if report["passed"]
              else "\nFAILED: see 'problems' and the status counts above.")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clients", type=int, default=24)
    parser.add_argument("--turns", type=int, default=3, help="messages per client")
    parser.add_argument("--delay", type=float, default=0.15, help="seconds the fake model takes per call")
    parser.add_argument("--max-concurrent", type=int, default=4)
    parser.add_argument("--queue-wait", type=float, default=2.0)
    args = parser.parse_args(argv)
    report = run(args.clients, args.turns, args.delay, args.max_concurrent, args.queue_wait)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
