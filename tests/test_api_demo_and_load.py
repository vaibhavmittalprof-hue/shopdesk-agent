"""The keyboard client and the load test, run against a REAL server on a real port (with the fake model)."""
import importlib
import socket
import threading
import time

import pytest

pytest.importorskip("uvicorn")

from tests.api_fixtures import PASSWORDS, settings                                      # noqa: F401,E402
from shopdesk.api import create_app                                                      # noqa: E402
from shopdesk.api.loadtest import free_port, run                                         # noqa: E402
from tests.test_graph_approval import LARGE, final, refunds_made, script, tool          # noqa: E402
from shopdesk.db import get_connection                                                   # noqa: E402


def test_a_light_load_breaks_nothing_and_never_mixes_up_conversations():
    report = run(clients=10, turns=2, delay=0.02, max_concurrent=2, queue_wait=0.1, quiet=True)
    assert report["problems"] == [] and report["server_errors_5xx_not_503"] == 0
    assert report["conversations_in_db"] == 10 and report["statuses"].get(200, 0) >= 10 * 3      # every sign-in and every message got through (retries aside)
    assert report["passed"]


def test_the_keyboard_client_can_chat_confirm_and_a_staff_member_can_approve(settings, monkeypatch):
    import uvicorn
    api_demo = importlib.import_module("api_demo")
    script(monkeypatch, tool("r1", "issue_refund", LARGE), final("Your refund has been issued."))
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(settings), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    url = f"http://127.0.0.1:{port}"
    try:
        token, role = api_demo.sign_in(url, "cust1", PASSWORDS["cust1"])
        assert role == "customer"
        shown, lines = [], []
        answers = iter(["I would like a full refund of my laptop, order 1010. I changed my mind.", "yes", "quit"])

        def ask(prompt):
            shown.append(prompt)
            return next(answers)
        api_demo.chat_loop(url, token, stream=True, ask=ask, say=lines.append)
        assert any("CONFIRM: Refund $2500.00 on order 1010" in p for p in shown) and any("needs your confirmation" in l for l in lines)
        assert any("agent> Your refund needs a staff member's approval" in l for l in lines)

        staff_token, staff_role = api_demo.sign_in(url, "anna", PASSWORDS["anna"])
        staff_lines = []
        staff_answers = iter(["approve", "q"])
        api_demo.staff_loop(url, staff_token, ask=lambda prompt: next(staff_answers), say=staff_lines.append)
        assert any("-> approved" in l for l in staff_lines)
        assert refunds_made(get_connection(settings.db_path)) == [(1010, 250000)]
    finally:
        server.should_exit = True
        thread.join(10)
