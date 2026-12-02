"""The API's own tables: users, and the rule that a staff approval can be claimed by only one caller."""
import pytest

from shopdesk.api import store
from shopdesk.db import get_connection


@pytest.fixture
def api_conn(conn):
    store.init_tables(conn)
    return conn


def test_users_are_checked_before_they_are_saved(api_conn, monkeypatch):
    from shopdesk.api import auth
    monkeypatch.setattr(auth, "PBKDF2_ITERATIONS", 1000)
    store.create_user(api_conn, "cust2", "customer", "long-enough-pw", 2)
    store.create_user(api_conn, "anna", "staff", "long-enough-pw")
    for args, message in [(("Bad Name", "staff", "long-enough-pw", None), "username"),
                          (("bob", "staff", "short", None), "at least"),
                          (("bob", "customer", "long-enough-pw", None), "needs a customer id"),
                          (("bob", "staff", "long-enough-pw", 2), "no customer id"),
                          (("bob", "customer", "long-enough-pw", 999), "no customer 999"),
                          (("bob", "admin", "long-enough-pw", None), "role"),
                          (("cust2", "customer", "long-enough-pw", 2), "already exists")]:
        with pytest.raises(ValueError, match=message):
            store.create_user(api_conn, *args)
    assert store.get_user(api_conn, "cust2")["password_hash"] != "long-enough-pw"
    store.create_user(api_conn, "cust2", "customer", "another-long-pw", 2, replace=True)          # a password reset


def test_only_one_caller_can_claim_a_pending_approval(api_conn):
    store.new_conversation(api_conn, "a" * 32, 1)
    approval_id = store.add_approval(api_conn, "a" * 32, 1, {"order_id": 1010, "amount_cents": 250000, "text": "t"})
    other = get_connection(api_conn.execute("PRAGMA database_list").fetchone()[2])
    assert store.claim_approval(api_conn, approval_id) is True
    assert store.claim_approval(other, approval_id) is False                       # the second one loses
    assert store.pending_approvals(api_conn) == []
    store.release_approval(api_conn, approval_id)                                  # a failed decision puts it back
    assert len(store.pending_approvals(api_conn)) == 1
    store.claim_approval(api_conn, approval_id)
    store.finish_approval(api_conn, approval_id, True, "anna")
    row = store.get_approval(api_conn, approval_id)
    assert row["status"] == "approved" and row["decided_by"] == "anna" and row["decided_at"]
    other.close()
