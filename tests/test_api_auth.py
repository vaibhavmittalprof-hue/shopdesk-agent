"""Passwords, tokens and settings: the pieces that decide who is calling."""
import pytest

from shopdesk.api import Settings, auth

SECRET = "k" * 40


def test_a_password_is_stored_as_a_salted_hash_and_checked_in_full():
    stored = auth.hash_password("correct horse battery", iterations=1000)
    assert "correct" not in stored and stored.startswith("pbkdf2_sha256$1000$")
    assert auth.verify_password("correct horse battery", stored)
    assert not auth.verify_password("correct horse batterx", stored)
    assert auth.hash_password("correct horse battery", iterations=1000) != stored          # a new salt every time


def test_a_damaged_stored_hash_never_matches():
    for broken in ("", "nonsense", "a$b$c$d", "pbkdf2_sha256$x$y$z"):
        assert auth.verify_password("anything", broken) is False


def test_a_token_carries_who_and_what_role():
    token = auth.make_token(SECRET, username="cust2", role="customer", customer_id=2, ttl_seconds=60, now=1000)
    claims = auth.read_token(SECRET, token, now=1010)
    assert claims["u"] == "cust2" and claims["role"] == "customer" and claims["cid"] == 2 and claims["exp"] == 1060


def test_a_changed_token_is_refused():
    token = auth.make_token(SECRET, username="cust2", role="customer", customer_id=2, ttl_seconds=60, now=1000)
    body, signature = token.split(".")
    other = auth.make_token(SECRET, username="anna", role="staff", customer_id=None, ttl_seconds=60, now=1000).split(".")[0]
    for forged in (f"{other}.{signature}", f"{body}.{signature[:-2]}AA", body, "", "a.b.c", f"{body}x.{signature}"):
        with pytest.raises(auth.TokenError):
            auth.read_token(SECRET, forged, now=1010)


def test_a_token_from_another_server_or_an_expired_one_is_refused():
    token = auth.make_token(SECRET, username="cust2", role="customer", customer_id=2, ttl_seconds=60, now=1000)
    with pytest.raises(auth.TokenError):
        auth.read_token("z" * 40, token, now=1010)
    with pytest.raises(auth.TokenError, match="expired"):
        auth.read_token(SECRET, token, now=1060)


def test_a_signed_token_with_a_customer_role_but_no_customer_id_is_refused():
    token = auth.make_token(SECRET, username="x", role="customer", customer_id=None, ttl_seconds=60, now=1000)
    with pytest.raises(auth.TokenError):
        auth.read_token(SECRET, token, now=1010)


def test_a_role_that_does_not_exist_cannot_be_signed():
    with pytest.raises(ValueError):
        auth.make_token(SECRET, username="x", role="admin", customer_id=None, ttl_seconds=60)


def test_the_server_will_not_start_with_a_short_secret():
    with pytest.raises(ValueError, match="at least 32"):
        Settings(secret="short")


def test_settings_from_the_environment_need_the_secret(monkeypatch):
    monkeypatch.delenv("SHOPDESK_API_SECRET", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)           # do not read the developer's real .env
    with pytest.raises(ValueError, match="SHOPDESK_API_SECRET is not set"):
        Settings.from_env()
    monkeypatch.setenv("SHOPDESK_API_SECRET", "q" * 40)
    monkeypatch.setenv("SHOPDESK_RATE_LIMIT", "7")
    assert Settings.from_env().rate_limit == 7
