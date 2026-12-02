"""
Who is calling: passwords and sign-in tokens, with nothing but the standard library.

  * A password is never stored. We keep a salted PBKDF2 hash (slow on purpose, so guessing is expensive).
  * A token is "<payload>.<signature>": the payload says who and what role and when it expires; the signature is an HMAC of the payload
    with a secret only the server knows. Change one character of the payload and the signature no longer matches.
  * The role (customer or staff) and the customer id live INSIDE the signed token. The request body can never claim them.
"""
import base64
import hashlib
import hmac
import json
import re
import secrets
import time

PBKDF2_ITERATIONS = 200_000
MIN_SECRET_CHARS = 32
MIN_PASSWORD_CHARS = 10
ROLES = ("customer", "staff")
USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{1,39}$")     # lower case on purpose: "staff:" + name is the approval identity


class TokenError(Exception):
    """The token is missing a piece, was changed, is for another server, or has expired."""


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


# ---------- passwords ----------

def hash_password(password: str, iterations: int | None = None) -> str:
    iterations = iterations or PBKDF2_ITERATIONS          # looked up when called, so a test can make it cheap
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt, digest = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), _unb64(salt), int(iterations))
        return hmac.compare_digest(candidate, _unb64(digest))
    except (ValueError, TypeError):
        return False


_DUMMY = None


def burn_time_like_a_real_check(password: str) -> None:
    """
    For a username that does not exist we still do one full hash, so "no such user" and "wrong password" take the same time
    and an attacker cannot tell which usernames exist.
    """
    global _DUMMY
    if _DUMMY is None:
        _DUMMY = hash_password("not-a-real-password")
    verify_password(password, _DUMMY)


# ---------- tokens ----------

def make_token(secret: str, *, username: str, role: str, customer_id: int | None, ttl_seconds: int, now: float | None = None) -> str:
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    issued = int(now if now is not None else time.time())
    payload = {"u": username, "role": role, "cid": customer_id, "iat": issued, "exp": issued + int(ttl_seconds)}
    body = _b64(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signature = _b64(hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{signature}"


def read_token(secret: str, token: str, now: float | None = None) -> dict:
    """The claims inside a valid token, or TokenError (with a reason that is safe to show)."""
    try:
        body, signature = token.split(".")
        expected = _b64(hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest())
        if not hmac.compare_digest(signature, expected):
            raise TokenError("the token is not valid")
        claims = json.loads(_unb64(body))
    except TokenError:
        raise
    except (ValueError, TypeError, UnicodeError):
        raise TokenError("the token is not valid") from None
    if not isinstance(claims, dict) or claims.get("role") not in ROLES or not isinstance(claims.get("u"), str):
        raise TokenError("the token is not valid")
    if claims["role"] == "customer" and not isinstance(claims.get("cid"), int):
        raise TokenError("the token is not valid")
    if int(claims.get("exp", 0)) <= int(now if now is not None else time.time()):
        raise TokenError("the token has expired: sign in again")
    return claims
