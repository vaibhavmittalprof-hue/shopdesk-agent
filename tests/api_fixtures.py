"""Shared set-up for the API tests: a seeded shop, four users, and a running app with a temporary save file."""
from contextlib import contextmanager

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("langgraph")

from fastapi.testclient import TestClient            # noqa: E402

from data.seed import main as seed_db                 # noqa: E402
from shopdesk.api import Settings, create_app, store  # noqa: E402
from shopdesk.api import auth                         # noqa: E402
from shopdesk.db import get_connection                # noqa: E402

SECRET = "t" * 48
PASSWORDS = {"cust1": "cust1-password!", "cust2": "cust2-password!", "cust3": "cust3-password!", "anna": "anna-password!!"}


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "PBKDF2_ITERATIONS", 1000)             # slow on purpose in real life; quick in tests
    seed_db(tmp_path / "shop.db", verbose=False)
    conn = get_connection(tmp_path / "shop.db")
    store.init_tables(conn)
    for name, customer_id in (("cust1", 1), ("cust2", 2), ("cust3", 3)):
        store.create_user(conn, name, "customer", PASSWORDS[name], customer_id)
    store.create_user(conn, "anna", "staff", PASSWORDS["anna"])
    conn.close()
    return Settings(secret=SECRET, db_path=tmp_path / "shop.db", checkpoint_path=tmp_path / "saved.db", trace_enabled=False,
                    rate_limit=1000, login_limit=1000, model_check=lambda: {"checked": True})


@contextmanager
def running(settings):
    """The app, started (the saved-conversations file is opened) and stopped (closed) like a real process."""
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        yield client


@pytest.fixture
def client(settings):
    with running(settings) as c:
        yield c


def sign_in(client, name):
    response = client.post("/login", json={"username": name, "password": PASSWORDS[name]})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}
