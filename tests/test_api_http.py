"""
The web server, end to end with the fake model: sign-in, roles, a conversation, the customer's yes, the staff approval and who is recorded,
a restart in the middle, the health check, and the refusals (wrong role, someone else's conversation, a stale answer, a double decision).
"""
import re

from tests.api_fixtures import PASSWORDS, client, running, settings, sign_in             # noqa: F401
from shopdesk.db import get_connection
from tests.test_graph_approval import ESCALATE, LARGE, REFUND, final, refunds_made, script, tickets_made, tool

ASK_SMALL = "I would like a refund of $20 on order 1001, I am keeping the shirt"
ASK_LARGE = "I would like a full refund of my laptop, order 1010. I changed my mind."


def shop(settings):
    return get_connection(settings.db_path)


def chat(client, who, message=ASK_SMALL, **extra):
    return client.post("/chat", json={"message": message, **extra}, headers=sign_in(client, who))


# ---------- signing in ----------

def test_signing_in_gives_a_token_and_the_role(client):
    response = client.post("/login", json={"username": "anna", "password": PASSWORDS["anna"]})
    assert response.status_code == 200 and response.json()["role"] == "staff" and response.json()["token_type"] == "bearer"


def test_a_wrong_password_and_an_unknown_user_get_the_same_answer(client):
    wrong = client.post("/login", json={"username": "cust2", "password": "not-the-password"})
    unknown = client.post("/login", json={"username": "nobody", "password": "whatever-it-is"})
    assert wrong.status_code == unknown.status_code == 401 and wrong.json() == unknown.json()


def test_no_token_or_a_bad_token_is_refused(client):
    assert client.post("/chat", json={"message": "hi"}).status_code == 401
    assert client.post("/chat", json={"message": "hi"}, headers={"Authorization": "Bearer nonsense"}).status_code == 401
    assert client.post("/chat", json={"message": "hi"}, headers={"Authorization": "Basic abc"}).status_code == 401
    assert client.get("/approvals/pending").status_code == 401


def test_roles_are_kept_apart(client):
    staff, customer = sign_in(client, "anna"), sign_in(client, "cust2")
    assert client.post("/chat", json={"message": "hi"}, headers=staff).status_code == 403
    assert client.get("/approvals/pending", headers=customer).status_code == 403
    assert client.post("/approvals/1/decision", json={"approved": True}, headers=customer).status_code == 403


# ---------- a plain conversation ----------

def test_a_message_gets_an_answer_and_a_conversation_id(client, monkeypatch):
    script(monkeypatch, final("Hello! How can I help?"))
    body = chat(client, "cust2", "hi").json()
    assert body["status"] == "idle" and body["text"] == "Hello! How can I help?" and body["approval"] is None
    assert re.fullmatch(r"[0-9a-f]{32}", body["conversation_id"])


def test_a_second_message_continues_the_same_conversation(client, monkeypatch):
    seen = script(monkeypatch, final("one"), final("two"))
    headers = sign_in(client, "cust2")
    first = client.post("/chat", json={"message": "hi"}, headers=headers).json()
    second = client.post("/chat", json={"message": "and again", "conversation_id": first["conversation_id"]}, headers=headers).json()
    assert second["conversation_id"] == first["conversation_id"] and second["text"] == "two"
    assert seen[1] > seen[0]                                         # the saved conversation was sent to the model, not a fresh one


def test_the_customer_id_comes_from_the_token_not_from_the_body(client, monkeypatch, settings):
    script(monkeypatch, tool("r1", "issue_refund", REFUND), final("I could not find that order."))
    body = chat(client, "cust3", ASK_SMALL, customer_id=2).json()            # customer 3 claims to be customer 2, whose order 1001 it is
    assert body["status"] == "idle" and body["approval"] is None             # no question was even shown: the order is not theirs
    assert refunds_made(shop(settings)) == []


def test_someone_elses_conversation_looks_like_it_does_not_exist(client, monkeypatch):
    script(monkeypatch, final("hello"))
    conversation_id = chat(client, "cust2", "hi").json()["conversation_id"]
    other = sign_in(client, "cust1")
    assert client.post("/chat", json={"message": "hi", "conversation_id": conversation_id}, headers=other).status_code == 404
    assert client.get(f"/conversations/{conversation_id}", headers=other).status_code == 404
    assert client.post(f"/conversations/{conversation_id}/confirm", json={"approved": True}, headers=other).status_code == 404
    unknown = client.get("/conversations/" + "0" * 32, headers=other)
    assert unknown.status_code == 404 and unknown.json() == client.get(f"/conversations/{conversation_id}", headers=other).json()


def test_bad_input_is_refused_before_the_agent_runs(client, monkeypatch):
    seen = script(monkeypatch)
    headers = sign_in(client, "cust2")
    assert client.post("/chat", json={"message": ""}, headers=headers).status_code == 422
    assert client.post("/chat", json={"message": "   "}, headers=headers).json()["error"]["code"] == "EMPTY_MESSAGE"
    assert client.post("/chat", json={"message": "x" * 2001}, headers=headers).json()["error"]["code"] == "MESSAGE_TOO_LONG"
    assert client.post("/chat", json={"message": "hi", "conversation_id": "not-an-id"}, headers=headers).status_code == 422
    assert client.post("/chat", json={"message": "hi", "conversation_id": "0" * 32}, headers=headers).status_code == 404
    assert client.post("/chat", content=b"x" * 70000, headers={**headers, "content-type": "application/json"}).status_code == 413
    assert seen == []                                                        # the model was never called


# ---------- a refund: the customer's yes ----------

def test_a_refund_asks_the_customer_then_makes_it_only_after_the_yes(client, monkeypatch, settings):
    script(monkeypatch, tool("r1", "issue_refund", REFUND), final("Your $20 refund is on its way."))
    headers = sign_in(client, "cust2")
    asked = client.post("/chat", json={"message": ASK_SMALL}, headers=headers).json()
    assert asked["status"] == "awaiting_customer" and asked["text"] == ""
    assert asked["approval"] == {"kind": "customer_confirmation", "order_id": 1001, "amount_cents": 2000,
                                 "text": "Refund $20.00 on order 1001? (Up to $50.00 can be refunded on this order.)"}
    assert refunds_made(shop(settings)) == []
    again = client.get(f"/conversations/{asked['conversation_id']}", headers=headers).json()     # a reloaded screen sees the same question
    assert again["status"] == "awaiting_customer" and again["approval"] == asked["approval"]

    done = client.post(f"/conversations/{asked['conversation_id']}/confirm", json={"approved": True, "order_id": 1001, "amount_cents": 2000},
                       headers=headers).json()
    assert done["status"] == "idle" and done["text"] == "Your $20 refund is on its way."
    assert refunds_made(shop(settings)) == [(1001, 2000)]
    assert client.post(f"/conversations/{asked['conversation_id']}/confirm", json={"approved": True}, headers=headers).status_code == 409


def test_a_no_makes_no_refund(client, monkeypatch, settings):
    script(monkeypatch, tool("r1", "issue_refund", REFUND), final("Understood, nothing was refunded."))
    headers = sign_in(client, "cust2")
    asked = client.post("/chat", json={"message": ASK_SMALL}, headers=headers).json()
    done = client.post(f"/conversations/{asked['conversation_id']}/confirm", json={"approved": False}, headers=headers).json()
    assert done["status"] == "idle" and done["text"] == "Understood, nothing was refunded." and refunds_made(shop(settings)) == []


def test_a_yes_to_a_different_amount_than_the_one_waiting_is_refused(client, monkeypatch, settings):
    script(monkeypatch, tool("r1", "issue_refund", REFUND), final("done"))
    headers = sign_in(client, "cust2")
    asked = client.post("/chat", json={"message": ASK_SMALL}, headers=headers).json()
    stale = client.post(f"/conversations/{asked['conversation_id']}/confirm", json={"approved": True, "amount_cents": 5000}, headers=headers)
    assert stale.status_code == 409 and stale.json()["error"]["code"] == "STALE_QUESTION"
    assert refunds_made(shop(settings)) == []
    assert client.get(f"/conversations/{asked['conversation_id']}", headers=headers).json()["status"] == "awaiting_customer"


def test_a_new_message_while_a_question_is_waiting_is_refused(client, monkeypatch):
    script(monkeypatch, tool("r1", "issue_refund", REFUND), final("done"))
    headers = sign_in(client, "cust2")
    asked = client.post("/chat", json={"message": ASK_SMALL}, headers=headers).json()
    blocked = client.post("/chat", json={"message": "hello?", "conversation_id": asked["conversation_id"]}, headers=headers)
    assert blocked.status_code == 409 and blocked.json()["error"]["code"] == "WAITING_FOR_ANSWER"


def test_confirming_when_nothing_is_waiting_is_refused(client, monkeypatch):
    script(monkeypatch, final("hello"))
    headers = sign_in(client, "cust2")
    conversation_id = client.post("/chat", json={"message": "hi"}, headers=headers).json()["conversation_id"]
    assert client.post(f"/conversations/{conversation_id}/confirm", json={"approved": True}, headers=headers).status_code == 409


# ---------- a large refund: the customer, then staff ----------

def large_to_staff_queue(client, monkeypatch, *replies):
    script(monkeypatch, tool("r1", "issue_refund", LARGE), *replies)
    customer = sign_in(client, "cust1")
    asked = client.post("/chat", json={"message": ASK_LARGE}, headers=customer).json()
    assert asked["status"] == "awaiting_customer" and asked["approval"]["amount_cents"] == 250000
    waiting = client.post(f"/conversations/{asked['conversation_id']}/confirm", json={"approved": True}, headers=customer).json()
    return customer, asked["conversation_id"], waiting


def test_a_large_refund_waits_for_staff_and_is_made_when_a_staff_member_approves(client, monkeypatch, settings):
    customer, conversation_id, waiting = large_to_staff_queue(client, monkeypatch, final("Your refund has been issued."))
    assert waiting["status"] == "awaiting_staff" and "staff member" in waiting["text"] and refunds_made(shop(settings)) == []
    assert client.get(f"/conversations/{conversation_id}", headers=customer).json()["status"] == "awaiting_staff"

    staff = sign_in(client, "anna")
    queue = client.get("/approvals/pending", headers=staff).json()["approvals"]
    assert len(queue) == 1 and queue[0]["order_id"] == 1010 and queue[0]["amount_cents"] == 250000 and queue[0]["conversation_id"] == conversation_id
    assert queue[0]["limit_cents"] == 20000 and "STAFF APPROVAL NEEDED" in queue[0]["text"]

    decided = client.post(f"/approvals/{queue[0]['approval_id']}/decision", json={"approved": True, "order_id": 1010, "amount_cents": 250000}, headers=staff)
    assert decided.status_code == 200 and decided.json()["decided_by"] == "anna" and decided.json()["decision"] == "approved"
    assert refunds_made(shop(settings)) == [(1010, 250000)]
    final_state = client.get(f"/conversations/{conversation_id}", headers=customer).json()
    assert final_state["status"] == "idle" and final_state["text"] == "Your refund has been issued."
    assert client.get("/approvals/pending", headers=staff).json()["approvals"] == []
    row = shop(settings).execute("SELECT status, decided_by FROM api_approvals").fetchone()
    assert (row["status"], row["decided_by"]) == ("approved", "anna")                   # WHO decided is on record


def test_a_second_decision_on_the_same_approval_is_refused(client, monkeypatch, settings):
    large_to_staff_queue(client, monkeypatch, final("Refund issued."))
    staff = sign_in(client, "anna")
    approval_id = client.get("/approvals/pending", headers=staff).json()["approvals"][0]["approval_id"]
    assert client.post(f"/approvals/{approval_id}/decision", json={"approved": True}, headers=staff).status_code == 200
    again = client.post(f"/approvals/{approval_id}/decision", json={"approved": True}, headers=staff)
    assert again.status_code == 409 and again.json()["error"]["code"] == "ALREADY_DECIDED"
    assert refunds_made(shop(settings)) == [(1010, 250000)]                              # made once


def test_a_staff_answer_for_a_different_amount_is_refused_and_the_approval_stays_in_the_queue(client, monkeypatch, settings):
    large_to_staff_queue(client, monkeypatch, final("Refund issued."))
    staff = sign_in(client, "anna")
    approval_id = client.get("/approvals/pending", headers=staff).json()["approvals"][0]["approval_id"]
    stale = client.post(f"/approvals/{approval_id}/decision", json={"approved": True, "amount_cents": 1000}, headers=staff)
    assert stale.status_code == 409 and refunds_made(shop(settings)) == []
    assert len(client.get("/approvals/pending", headers=staff).json()["approvals"]) == 1


def test_an_unknown_approval_is_not_found(client):
    assert client.post("/approvals/999/decision", json={"approved": True}, headers=sign_in(client, "anna")).status_code == 404


def test_when_staff_decline_nothing_is_refunded_and_a_ticket_exists(client, monkeypatch, settings):
    customer, conversation_id, _ = large_to_staff_queue(client, monkeypatch, final("A human agent will review your request and follow up."))
    staff = sign_in(client, "anna")
    approval_id = client.get("/approvals/pending", headers=staff).json()["approvals"][0]["approval_id"]
    decided = client.post(f"/approvals/{approval_id}/decision", json={"approved": False}, headers=staff).json()
    assert decided["decision"] == "declined"
    assert refunds_made(shop(settings)) == [] and tickets_made(shop(settings)) == 1          # the ticket was made by our code, not left to the model
    assert client.get(f"/conversations/{conversation_id}", headers=customer).json()["status"] == "idle"


# ---------- a restart in the middle ----------

def test_a_waiting_refund_survives_a_server_restart(monkeypatch, settings):
    script(monkeypatch, tool("r1", "issue_refund", LARGE), final("Your refund has been issued."))
    with running(settings) as first:
        customer = sign_in(first, "cust1")
        conversation_id = first.post("/chat", json={"message": ASK_LARGE}, headers=customer).json()["conversation_id"]
        assert first.post(f"/conversations/{conversation_id}/confirm", json={"approved": True}, headers=customer).json()["status"] == "awaiting_staff"
    with running(settings) as second:                                         # everything from the first server is gone: a new process
        staff = sign_in(second, "anna")
        approval_id = second.get("/approvals/pending", headers=staff).json()["approvals"][0]["approval_id"]
        assert second.post(f"/approvals/{approval_id}/decision", json={"approved": True}, headers=staff).status_code == 200
        assert refunds_made(shop(settings)) == [(1010, 250000)]
        assert second.get(f"/conversations/{conversation_id}", headers=sign_in(second, "cust1")).json()["text"] == "Your refund has been issued."


# ---------- health ----------

def test_health_checks_the_database_the_saved_conversations_and_the_model(client):
    body = client.get("/health").json()
    assert client.get("/health").status_code == 200 and body["status"] == "ok"
    assert set(body["checks"]) == {"database", "checkpoints", "model"} and all(c["ok"] for c in body["checks"].values())
    assert client.get("/live").json() == {"status": "ok"}


def test_health_says_which_part_is_down_and_does_not_leak_the_error_text(settings):
    def broken():
        raise RuntimeError("secret detail: sk-ant-should-not-appear")
    settings.model_check = broken
    with running(settings) as client:
        response = client.get("/health")
        assert response.status_code == 503 and response.json()["status"] == "degraded"
        assert response.json()["checks"]["model"] == {"ok": False, "problem": "RuntimeError"}
        assert response.json()["checks"]["database"]["ok"] is True and "sk-ant" not in response.text
        assert client.get("/live").status_code == 200                           # the process itself is fine


def test_a_model_failure_is_reported_politely_and_never_shows_the_error_text(client, monkeypatch):
    def boom(messages, tools=None, system=None, on_retry=None):
        raise RuntimeError("database password is hunter2")
    monkeypatch.setattr("shopdesk.agent.loop.chat", boom)
    response = chat(client, "cust2", "hi")
    assert response.status_code == 200 and response.json()["stop_reason"] == "model_error" and "hunter2" not in response.text


def test_an_unexpected_error_in_the_server_is_hidden_from_the_caller(client, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("database password is hunter2")
    monkeypatch.setattr("shopdesk.api.app.run_agent_graph", boom)
    response = chat(client, "cust2", "hi")
    assert response.status_code == 500 and "hunter2" not in response.text and response.json()["error"]["code"] == "SERVER_ERROR"
