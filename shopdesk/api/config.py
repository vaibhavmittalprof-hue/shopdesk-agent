"""Every setting of the server in one place, read from environment variables (the .env file works too)."""
import os
from dataclasses import dataclass
from pathlib import Path

from shopdesk.api.auth import MIN_SECRET_CHARS
from shopdesk.db import DB_PATH

ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class Settings:
    secret: str                                   # signs the sign-in tokens. Keep it out of git. At least 32 characters.
    db_path: Path = DB_PATH                       # the shop database (customers, orders, refunds, tickets, and the API's own tables)
    checkpoint_path: Path = ROOT / "data" / "checkpoints.db"      # where paused and past conversations are saved
    trace_dir: Path | None = ROOT / "traces" / "api"
    trace_enabled: bool = True
    token_ttl_seconds: int = 3600
    rate_limit: int = 20                          # requests per user ...
    rate_window_seconds: float = 60.0             # ... per window
    login_limit: int = 5                          # sign-in attempts per address+username ...
    login_window_seconds: float = 60.0            # ... per window
    max_concurrent: int = 4                       # agent runs at the same time; each can wait on the model for seconds
    queue_wait_seconds: float = 2.0               # how long a request may wait for a free slot before "busy"
    request_timeout_seconds: float = 90.0         # how long a client waits for an answer
    max_message_chars: int = 2000
    max_body_bytes: int = 65536
    health_timeout_seconds: float = 5.0
    health_model_ttl_seconds: float = 30.0        # the model check is cached, so a busy health probe cannot spend your rate limit
    model_check: object = None                    # a function returning a dict, or raising; None = the real model client's token-count call

    def __post_init__(self):
        if not isinstance(self.secret, str) or len(self.secret) < MIN_SECRET_CHARS:
            raise ValueError(f"SHOPDESK_API_SECRET must be at least {MIN_SECRET_CHARS} characters "
                             "(make one with: python -c \"import secrets; print(secrets.token_urlsafe(48))\")")
        self.db_path, self.checkpoint_path = Path(self.db_path), Path(self.checkpoint_path)
        if self.trace_dir is not None:
            self.trace_dir = Path(self.trace_dir)

    @classmethod
    def from_env(cls):
        from dotenv import load_dotenv
        load_dotenv()
        env = os.environ
        if not env.get("SHOPDESK_API_SECRET"):
            raise ValueError("SHOPDESK_API_SECRET is not set. Add a line to your .env file: "
                             "SHOPDESK_API_SECRET=<48 random characters> (make one with: python -c \"import secrets; print(secrets.token_urlsafe(48))\")")
        values = {"secret": env["SHOPDESK_API_SECRET"]}
        if env.get("SHOPDESK_API_DB"):
            values["db_path"] = Path(env["SHOPDESK_API_DB"])
        if env.get("SHOPDESK_CHECKPOINT_DB"):
            values["checkpoint_path"] = Path(env["SHOPDESK_CHECKPOINT_DB"])
        for name, field, kind in (("SHOPDESK_RATE_LIMIT", "rate_limit", int), ("SHOPDESK_MAX_CONCURRENT", "max_concurrent", int),
                                  ("SHOPDESK_REQUEST_TIMEOUT", "request_timeout_seconds", float),
                                  ("SHOPDESK_TOKEN_TTL", "token_ttl_seconds", int)):
            if env.get(name):
                values[field] = kind(env[name])
        return cls(**values)
