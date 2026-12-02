"""Keeping the server alive under pressure: rate limits, a cap on runs at once, time limits, and the progress stream."""
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from tests.api_fixtures import PASSWORDS, running, settings, sign_in                   # noqa: F401
from shopdesk.agent import loop
from shopdesk.api.limits import RateLimiter
from tests.test_graph_approval import REFUND, final, script, tool
from tests.test_api_http import ASK_SMALL


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_the_rate_limiter_counts_per_key_and_forgets_old_requests():
    clock = Clock()
    limiter = RateLimiter(2, 10, clock=clock)
    assert limiter.check("a") == 0 and limiter.check("a") == 0
    wait = limiter.check("a")
    assert 9.9 < wait <= 10                                    # told how long to wait
    assert limiter.check("b") == 0                             # another key is unaffected
    clock.now = 10.5
    assert limiter.check("a") == 0                             # the window has passed


def slow_model(monkeypatch, *replies):
    """A model that waits for permission: `started` says a run is inside the model, `release` lets it answer."""
    started, release, queue = threading.Event(), threading.Event(), list(replies)

    def chat(messages, tools=None, system=None, on_retry=None):
        started.set()
        assert release.wait(15), "the test forgot to release the fake model"
        return queue.pop(0)
    monkeypatch.setattr(loop, "chat", chat)
    return started, release


def test_a_user_who_sends_too_many_requests_is_slowed_down_and_others_are_not(settings, monkeypatch):
    settings.rate_limit, settings.rate_window_seconds = 2, 60
    script(monkeypatch, final("one"), final("two"), final("other"))
    with running(settings) as client:
        mine = sign_in(client, "cust2")
        assert client.post("/chat", json={"message": "a"}, headers=mine).status_code == 200
        assert client.post("/chat", json={"message": "b"}, headers=mine).status_code == 200
        blocked = client.post("/chat", json={"message": "c"}, headers=mine)
        assert blocked.status_code == 429 and int(blocked.headers["Retry-After"]) >= 1 and blocked.json()["error"]["code"] == "RATE_LIMITED"
        assert client.post("/chat", json={"message": "d"}, headers=sign_in(client, "cust1")).status_code == 200


def test_too_many_sign_in_guesses_are_stopped(settings):
    settings.login_limit, settings.login_window_seconds = 3, 60
    with running(settings) as client:
        codes = [client.post("/login", json={"username": "cust2", "password": f"wrong-guess-{i}"}).status_code for i in range(5)]
        assert codes == [401, 401, 401, 429, 429]
        assert client.post("/login", json={"username": "cust3", "password": PASSWORDS["cust3"]}).status_code == 200      # another name is fine


def test_when_all_slots_are_busy_the_next_request_gets_busy_not_a_hang(settings, monkeypatch):
    settings.max_concurrent, settings.queue_wait_seconds = 1, 0.2
    started, release = slow_model(monkeypatch, final("first answer"))
    with running(settings) as client, ThreadPoolExecutor(1) as pool:
        first = pool.submit(lambda: client.post("/chat", json={"message": "hi"}, headers=sign_in(client, "cust2")))
        assert started.wait(10)
        busy = client.post("/chat", json={"message": "hi"}, headers=sign_in(client, "cust1"))
        assert busy.status_code == 503 and busy.json()["error"]["code"] == "BUSY" and busy.headers["Retry-After"] == "1"
        release.set()
        assert first.result(10).status_code == 200


def test_a_slow_run_times_out_for_the_client_but_keeps_its_slot_and_its_conversation_until_it_really_ends(settings, monkeypatch):
    settings.max_concurrent, settings.queue_wait_seconds, settings.request_timeout_seconds = 1, 0.2, 0.4
    started, release = slow_model(monkeypatch, final("late answer"))
    with running(settings) as client:
        mine = sign_in(client, "cust2")
        timed_out = client.post("/chat", json={"message": "hi"}, headers=mine)
        assert timed_out.status_code == 504 and timed_out.json()["error"]["code"] == "TIMEOUT"
        conversation_id = timed_out.json()["error"]["conversation_id"]          # the client can still find its conversation
        assert started.is_set()
        # the run is still going: the same conversation is busy, and the one slot is still taken
        assert client.post("/chat", json={"message": "again", "conversation_id": conversation_id}, headers=mine).status_code in (409, 503)
        assert client.post("/chat", json={"message": "hi"}, headers=sign_in(client, "cust1")).status_code == 503
        release.set()
        for _ in range(100):                                                      # when the run really ends, the answer is saved
            state = client.get(f"/conversations/{conversation_id}", headers=mine).json()
            if state["text"]:
                break
            time.sleep(0.05)
        assert state["text"] == "late answer" and state["status"] == "idle"
        script(monkeypatch, final("fine now"))                                    # and the slot and the conversation are free again
        assert client.post("/chat", json={"message": "again", "conversation_id": conversation_id}, headers=mine).json()["text"] == "fine now"


# ---------- the progress stream ----------

def stream(client, headers, message=ASK_SMALL, **extra):
    with client.stream("POST", "/chat/stream", json={"message": message, **extra}, headers=headers) as response:
        assert response.status_code == 200
        text = "".join(response.iter_text())
    events = []
    for block in text.strip().split("\n\n"):
        events.append((re.search(r"^event: (.*)$", block, re.M).group(1), json.loads(re.search(r"^data: (.*)$", block, re.M).group(1))))
    return events


def test_the_stream_reports_progress_and_ends_with_the_answer(settings, monkeypatch):
    script(monkeypatch, tool("t1", "check_refund_eligibility", {"order_id": 1001}), final("Order 1001 can be refunded."))
    with running(settings) as client:
        events = stream(client, sign_in(client, "cust2"), "Can I get a refund on order 1001?")
    names = [name for name, _ in events]
    assert names == ["started", "thinking", "tool", "thinking", "done"]
    assert re.fullmatch(r"[0-9a-f]{32}", events[0][1]["conversation_id"])
    assert events[2][1] == {"name": "check_refund_eligibility", "ok": True}                # a name and a flag, never the arguments or results
    assert events[-1][1]["status"] == "idle" and events[-1][1]["text"] == "Order 1001 can be refunded."
    assert events[-1][1]["conversation_id"] == events[0][1]["conversation_id"]


def test_the_stream_tells_the_screen_when_it_must_ask_a_question(settings, monkeypatch):
    script(monkeypatch, tool("r1", "issue_refund", REFUND), final("done"))
    with running(settings) as client:
        events = stream(client, sign_in(client, "cust2"))
    assert [name for name, _ in events][-2:] == ["approval", "done"]
    assert events[-2][1] == {"kind": "customer_confirmation"}
    assert events[-1][1]["status"] == "awaiting_customer" and events[-1][1]["approval"]["amount_cents"] == 2000


def test_a_refusal_before_the_stream_starts_is_a_normal_error_status(settings, monkeypatch):
    script(monkeypatch)
    with running(settings) as client:
        assert client.post("/chat/stream", json={"message": "hi"}).status_code == 401
        assert client.post("/chat/stream", json={"message": "hi"}, headers=sign_in(client, "anna")).status_code == 403
        assert client.post("/chat/stream", json={"message": ""}, headers=sign_in(client, "cust2")).status_code == 422


def test_a_problem_found_while_streaming_arrives_as_an_error_event(settings, monkeypatch):
    script(monkeypatch, tool("r1", "issue_refund", REFUND), final("done"))
    with running(settings) as client:
        headers = sign_in(client, "cust2")
        waiting = stream(client, headers)[-1][1]["conversation_id"]
        events = stream(client, headers, "hello?", conversation_id=waiting)            # a new message while a question is waiting
    assert events[-1][0] == "error" and events[-1][1]["code"] == "WAITING_FOR_ANSWER" and events[-1][1]["status"] == 409


def test_the_stream_is_refused_as_busy_before_it_starts_when_no_slot_is_free(settings, monkeypatch):
    settings.max_concurrent, settings.queue_wait_seconds = 1, 0.2
    started, release = slow_model(monkeypatch, final("first"))
    with running(settings) as client, ThreadPoolExecutor(1) as pool:
        first = pool.submit(lambda: client.post("/chat", json={"message": "hi"}, headers=sign_in(client, "cust2")))
        assert started.wait(10)
        refused = client.post("/chat/stream", json={"message": "hi"}, headers=sign_in(client, "cust1"))
        assert refused.status_code == 503
        release.set()
        assert first.result(10).status_code == 200
