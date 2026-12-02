"""
The web server (Module 10): the graph agent behind HTTP.

    POST /login                           sign in, get a token (customer or staff)
    POST /chat                            a customer message -> the agent's answer, or a pause that asks for a yes
    POST /chat/stream                     the same, as a stream of progress events ending in the answer
    GET  /conversations/{id}              where a conversation stands (the owner only)
    POST /conversations/{id}/confirm      the customer's yes or no to the exact refund shown
    GET  /approvals/pending               staff only: refunds waiting for a decision
    POST /approvals/{id}/decision         staff only: approve or decline
    GET  /health   /live                  deep check (database, saved conversations, model) / "the process is up"

Rules the server enforces in CODE, as the agent does:
  * who you are and your role come from the signed token, never from the request body;
  * a customer can only see and answer their own conversations (anyone else's id looks like "not found");
  * only a staff token can approve, and the approval records WHO ("staff:anna");
  * one run per conversation at a time; a limited number of runs at once; a limit on requests per user; a time limit per request.

One process: the locks, limits and slot counter live in this process's memory. To run several server processes they would have to
move to a shared store (for example Redis); the conversations themselves are already shared (SQLite file).
"""
import asyncio
import json
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any

import anyio.to_thread
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from shopdesk.api import store
from shopdesk.api.auth import TokenError, burn_time_like_a_real_check, make_token, read_token, verify_password
from shopdesk.api.config import Settings
from shopdesk.api.events import ListeningTracer, progress_event
from shopdesk.api.health import default_model_check, describe_failure
from shopdesk.api.limits import RateLimiter
from shopdesk.db import get_connection
from shopdesk.graph import decision_for, open_checkpointer, pending_approval, resume_agent_graph, run_agent_graph
from shopdesk.tracing import Tracer

CONVERSATION_ID = r"^[0-9a-f]{32}$"
STAFF_WAITING_TEXT = "Your refund needs a staff member's approval. This conversation will be updated when it has been decided."


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, retry_after: float | None = None, extra: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.retry_after, self.extra = status, code, message, retry_after, extra or {}


@dataclass
class User:
    username: str
    role: str
    customer_id: int | None


@dataclass
class Runtime:
    settings: Settings
    saver: Any
    executor: ThreadPoolExecutor
    gate: asyncio.Semaphore
    limiter: RateLimiter
    login_limiter: RateLimiter
    locks: dict
    locks_guard: threading.Lock
    health_cache: dict


# ---------- request bodies ----------

class LoginBody(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=200)


class ChatBody(BaseModel):
    message: str = Field(min_length=1)
    conversation_id: str | None = Field(default=None, pattern=CONVERSATION_ID)


class ConfirmBody(BaseModel):
    approved: bool
    order_id: int | None = None          # optional: the order and amount the person LOOKED AT; if they differ from the
    amount_cents: int | None = None      # question that is waiting, the answer is refused (a stale screen cannot say yes)


class DecisionBody(BaseModel):
    approved: bool
    order_id: int | None = None
    amount_cents: int | None = None


# ---------- helpers that run inside the worker threads ----------

@contextmanager
def conversation_lock(rt: Runtime, thread_id: str):
    """One run per conversation at a time. Not waiting: a second request gets 'busy' straight away."""
    with rt.locks_guard:
        lock = rt.locks.setdefault(thread_id, threading.Lock())
    if not lock.acquire(blocking=False):
        raise ApiError(409, "CONVERSATION_BUSY", "This conversation is still working on the previous request. Try again in a moment.")
    try:
        yield
    finally:
        lock.release()


def thread_id_for(customer_id: int, conversation_id: str) -> str:
    return f"{customer_id}:{conversation_id}"


def customer_view(shown: dict) -> dict:
    return {"kind": shown["kind"], "text": shown["text"], "order_id": shown["order_id"], "amount_cents": shown["amount_cents"]}


def record(conn, conversation_id: str, customer_id: int, result) -> dict:
    """Save where the conversation stands and build the reply for the customer."""
    base = {"conversation_id": conversation_id, "stop_reason": result.stop_reason, "run_id": result.run_id,
            "cost_usd": round(float(result.cost_usd), 6)}
    if result.stop_reason == "awaiting_approval":
        shown = result.approval
        if shown["kind"] == "staff_approval":
            store.set_conversation(conn, conversation_id, "awaiting_staff", "")
            store.add_approval(conn, conversation_id, customer_id, shown)
            return {**base, "status": "awaiting_staff", "text": STAFF_WAITING_TEXT, "approval": None}
        store.set_conversation(conn, conversation_id, "awaiting_customer", "")
        return {**base, "status": "awaiting_customer", "text": "", "approval": customer_view(shown)}
    store.set_conversation(conn, conversation_id, "idle", result.text)
    return {**base, "status": "idle", "text": result.text, "approval": None}


def own_conversation(conn, conversation_id: str, customer_id: int):
    """The row, or 'not found'. Someone else's conversation looks exactly like one that does not exist."""
    row = store.get_conversation(conn, conversation_id)
    if row is None or row["customer_id"] != customer_id:
        raise ApiError(404, "NOT_FOUND", "There is no such conversation.")
    return row


def chat_work(rt: Runtime, user: User, conversation_id: str, create: bool, message: str, tracer) -> dict:
    thread_id = thread_id_for(user.customer_id, conversation_id)
    with conversation_lock(rt, thread_id):
        conn = get_connection(rt.settings.db_path)
        try:
            if create:
                store.new_conversation(conn, conversation_id, user.customer_id)
            else:
                row = own_conversation(conn, conversation_id, user.customer_id)
                if row["status"] != "idle":
                    raise ApiError(409, "WAITING_FOR_ANSWER", "This conversation is waiting for an answer to a question first "
                                   f"({row['status'].replace('_', ' ')}).")
            try:
                result = run_agent_graph(message, customer_id=user.customer_id, conn=conn, thread_id=thread_id,
                                         checkpointer=rt.saver, require_approval=True, tracer=tracer)
            except ValueError as exc:
                raise ApiError(409, "CONVERSATION_STATE", str(exc)) from None
            return record(conn, conversation_id, user.customer_id, result)
        finally:
            conn.close()


def confirm_work(rt: Runtime, user: User, conversation_id: str, body: ConfirmBody, tracer) -> dict:
    thread_id = thread_id_for(user.customer_id, conversation_id)
    with conversation_lock(rt, thread_id):
        conn = get_connection(rt.settings.db_path)
        try:
            row = own_conversation(conn, conversation_id, user.customer_id)
            if row["status"] != "awaiting_customer":
                raise ApiError(409, "NOTHING_TO_CONFIRM", "This conversation is not waiting for your confirmation.")
            shown = pending_approval(thread_id=thread_id, checkpointer=rt.saver)
            if shown is None or shown["kind"] != "customer_confirmation":
                raise ApiError(409, "NOTHING_TO_CONFIRM", "This conversation is not waiting for your confirmation.")
            if (body.order_id is not None and body.order_id != shown["order_id"]) or \
                    (body.amount_cents is not None and body.amount_cents != shown["amount_cents"]):
                raise ApiError(409, "STALE_QUESTION", "The refund you answered is not the one that is waiting. Reload the conversation.")
            result = resume_agent_graph(decision_for(shown, body.approved), thread_id=thread_id, checkpointer=rt.saver,
                                        conn=conn, tracer=tracer)
            return record(conn, conversation_id, user.customer_id, result)
        finally:
            conn.close()


def decision_work(rt: Runtime, staff: User, approval_id: int, body: DecisionBody, tracer) -> dict:
    conn = get_connection(rt.settings.db_path)
    try:
        row = store.get_approval(conn, approval_id)
        if row is None:
            raise ApiError(404, "NOT_FOUND", "There is no such approval.")
        thread_id = thread_id_for(row["customer_id"], row["conversation_id"])
        with conversation_lock(rt, thread_id):
            if not store.claim_approval(conn, approval_id):
                raise ApiError(409, "ALREADY_DECIDED", "This approval has already been decided, or is being decided right now.")
            try:
                shown = pending_approval(thread_id=thread_id, checkpointer=rt.saver)
                if shown is None or shown["kind"] != "staff_approval" or list(shown["for"]) != [row["order_id"], row["amount_cents"]]:
                    raise ApiError(409, "STALE_QUESTION", "The conversation is no longer waiting for this approval.")
                if (body.order_id is not None and body.order_id != row["order_id"]) or \
                        (body.amount_cents is not None and body.amount_cents != row["amount_cents"]):
                    raise ApiError(409, "STALE_QUESTION", "The order or amount you answered is not the one that is waiting.")
                result = resume_agent_graph(decision_for(shown, body.approved, by=f"staff:{staff.username}"), thread_id=thread_id,
                                            checkpointer=rt.saver, conn=conn, tracer=tracer)
                store.finish_approval(conn, approval_id, body.approved, staff.username)
                record(conn, row["conversation_id"], row["customer_id"], result)
                return {"approval_id": approval_id, "decision": "approved" if body.approved else "declined",
                        "decided_by": staff.username, "conversation_id": row["conversation_id"]}
            except BaseException:
                store.release_approval(conn, approval_id)          # the decision did not happen: put it back in the queue
                raise
    finally:
        conn.close()


def approval_row_view(row) -> dict:
    detail = json.loads(row["detail"])
    return {"approval_id": row["id"], "conversation_id": row["conversation_id"], "customer_id": row["customer_id"],
            "order_id": row["order_id"], "amount_cents": row["amount_cents"], "text": detail.get("text", ""),
            "already_refunded_cents": detail.get("already_refunded_cents"), "limit_cents": detail.get("limit_cents"),
            "requested_at": row["requested_at"]}


# ---------- the app ----------

def create_app(settings: Settings, *, checkpointer=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        conn = get_connection(settings.db_path)
        try:
            store.init_tables(conn)
        finally:
            conn.close()
        settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        executor = ThreadPoolExecutor(max_workers=settings.max_concurrent, thread_name_prefix="agent")
        try:
            if checkpointer is not None:
                saver, closer = checkpointer, None
            else:
                closer = open_checkpointer(settings.checkpoint_path)
                saver = closer.__enter__()
            app.state.rt = Runtime(settings, saver, executor, asyncio.Semaphore(settings.max_concurrent),
                                   RateLimiter(settings.rate_limit, settings.rate_window_seconds),
                                   RateLimiter(settings.login_limit, settings.login_window_seconds),
                                   {}, threading.Lock(), {})
            yield
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
            if closer is not None:
                closer.__exit__(None, None, None)

    app = FastAPI(title="ShopDesk", lifespan=lifespan)

    def rt_of(request: Request) -> Runtime:
        return request.app.state.rt

    # ----- errors -----

    @app.exception_handler(ApiError)
    async def api_error(request, exc: ApiError):
        headers = {"Retry-After": str(max(1, int(exc.retry_after + 0.999)))} if exc.retry_after else None
        return JSONResponse({"error": {"code": exc.code, "message": exc.message, **exc.extra}}, status_code=exc.status, headers=headers)

    @app.exception_handler(Exception)
    async def unexpected(request, exc: Exception):
        return JSONResponse({"error": {"code": "SERVER_ERROR", "message": "Something went wrong on our side."}}, status_code=500)

    @app.middleware("http")
    async def limit_body_size(request: Request, call_next):
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > settings.max_body_bytes:
            return JSONResponse({"error": {"code": "TOO_LARGE", "message": "The request is too large."}}, status_code=413)
        return await call_next(request)

    # ----- who is calling -----

    def current_user(request: Request) -> User:
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise ApiError(401, "NOT_SIGNED_IN", "Sign in first: send 'Authorization: Bearer <token>'.")
        try:
            claims = read_token(settings.secret, token.strip())
        except TokenError as exc:
            raise ApiError(401, "BAD_TOKEN", str(exc)) from None
        return User(claims["u"], claims["role"], claims.get("cid"))

    def customer_user(user: User = Depends(current_user)) -> User:
        if user.role != "customer":
            raise ApiError(403, "WRONG_ROLE", "This is for customers.")
        return user

    def staff_user(user: User = Depends(current_user)) -> User:
        if user.role != "staff":
            raise ApiError(403, "WRONG_ROLE", "This is for staff only.")
        return user

    def throttle(request: Request, user: User) -> None:
        wait = rt_of(request).limiter.check(user.username)
        if wait:
            raise ApiError(429, "RATE_LIMITED", "Too many requests. Slow down a little.", retry_after=wait)

    # ----- running blocking work -----

    async def start_work(rt: Runtime, function):
        """Take a free slot (or answer 'busy' after a short wait) and start the blocking work in a worker thread."""
        try:
            await asyncio.wait_for(rt.gate.acquire(), rt.settings.queue_wait_seconds)
        except asyncio.TimeoutError:
            raise ApiError(503, "BUSY", "The server is busy. Try again in a moment.", retry_after=1) from None
        try:
            future = asyncio.get_running_loop().run_in_executor(rt.executor, function)
        except BaseException:
            rt.gate.release()
            raise
        future.add_done_callback(lambda _f: rt.gate.release())       # the slot comes back when the work REALLY ends, even after a timeout
        future.add_done_callback(lambda f: f.cancelled() or f.exception())    # (an unread error would only print a warning)
        return future

    async def finish_work(rt: Runtime, future, conversation_id: str | None = None):
        try:
            return await asyncio.wait_for(asyncio.shield(future), rt.settings.request_timeout_seconds)
        except asyncio.TimeoutError:
            raise ApiError(504, "TIMEOUT", "This is taking too long. It may still finish: check GET /conversations/<id> in a moment.",
                           extra={"conversation_id": conversation_id} if conversation_id else None) from None

    def tracer_for(settings_: Settings, listener=None):
        enabled = settings_.trace_enabled and settings_.trace_dir is not None
        directory = settings_.trace_dir if enabled else None
        return ListeningTracer(listener, directory=directory, enabled=enabled) if listener else Tracer(directory=directory, enabled=enabled)

    def check_message(message: str) -> str:
        text = message.strip()
        if not text:
            raise ApiError(422, "EMPTY_MESSAGE", "The message is empty.")
        if len(text) > settings.max_message_chars:
            raise ApiError(422, "MESSAGE_TOO_LONG", f"Messages can be at most {settings.max_message_chars} characters.")
        return text

    # ----- endpoints -----

    @app.post("/login")
    async def login(body: LoginBody, request: Request):
        rt = rt_of(request)
        wait = rt.login_limiter.check(f"{request.client.host if request.client else '?'}|{body.username.lower()}")
        if wait:
            raise ApiError(429, "RATE_LIMITED", "Too many sign-in attempts. Wait a little.", retry_after=wait)

        def check():
            conn = get_connection(settings.db_path)
            try:
                row = store.get_user(conn, body.username.strip().lower())
            finally:
                conn.close()
            if row is None:
                burn_time_like_a_real_check(body.password)
                return None
            return row if verify_password(body.password, row["password_hash"]) else None

        row = await anyio.to_thread.run_sync(check)
        if row is None:
            raise ApiError(401, "BAD_LOGIN", "Wrong username or password.")       # the same answer for both, on purpose
        token = make_token(settings.secret, username=row["username"], role=row["role"], customer_id=row["customer_id"],
                           ttl_seconds=settings.token_ttl_seconds)
        return {"access_token": token, "token_type": "bearer", "role": row["role"], "expires_in": settings.token_ttl_seconds}

    @app.post("/chat")
    async def chat(body: ChatBody, request: Request, user: User = Depends(customer_user)):
        rt = rt_of(request)
        throttle(request, user)
        message = check_message(body.message)
        create = body.conversation_id is None
        conversation_id = body.conversation_id or uuid.uuid4().hex
        future = await start_work(rt, partial(chat_work, rt, user, conversation_id, create, message, tracer_for(settings)))
        return await finish_work(rt, future, conversation_id)

    @app.post("/chat/stream")
    async def chat_stream(body: ChatBody, request: Request, user: User = Depends(customer_user)):
        """Progress while the agent works ("thinking", "tool", "approval"), then "done" with the same answer /chat gives."""
        rt = rt_of(request)
        throttle(request, user)
        message = check_message(body.message)
        create = body.conversation_id is None
        conversation_id = body.conversation_id or uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def listener(kind, fields):
            event = progress_event(kind, fields)
            if event:
                loop.call_soon_threadsafe(queue.put_nowait, event)

        future = await start_work(rt, partial(chat_work, rt, user, conversation_id, create, message, tracer_for(settings, listener)))

        def finished(f):
            if f.cancelled():
                queue.put_nowait(("error", {"code": "CANCELLED", "message": "The request was cancelled."}))
            elif isinstance(f.exception(), ApiError):
                e = f.exception()
                queue.put_nowait(("error", {"code": e.code, "message": e.message, "status": e.status}))
            elif f.exception():
                queue.put_nowait(("error", {"code": "SERVER_ERROR", "message": "Something went wrong on our side.", "status": 500}))
            else:
                queue.put_nowait(("done", f.result()))
        future.add_done_callback(finished)

        def sse(name, data):
            return f"event: {name}\ndata: {json.dumps(data)}\n\n"

        async def events():
            deadline = loop.time() + settings.request_timeout_seconds
            yield sse("started", {"conversation_id": conversation_id})
            while True:
                try:
                    name, data = await asyncio.wait_for(queue.get(), max(0.0, deadline - loop.time()))
                except asyncio.TimeoutError:
                    yield sse("error", {"code": "TIMEOUT", "message": "This is taking too long. It may still finish: check GET /conversations/<id>.",
                                        "status": 504})
                    return
                yield sse(name, data)
                if name in ("done", "error"):
                    return
        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/conversations/{conversation_id}")
    async def conversation(conversation_id: str, request: Request, user: User = Depends(customer_user)):
        rt = rt_of(request)
        if not re.match(CONVERSATION_ID, conversation_id):
            raise ApiError(404, "NOT_FOUND", "There is no such conversation.")
        throttle(request, user)

        def read():
            conn = get_connection(settings.db_path)
            try:
                row = own_conversation(conn, conversation_id, user.customer_id)
            finally:
                conn.close()
            approval = None
            if row["status"] == "awaiting_customer":
                shown = pending_approval(thread_id=thread_id_for(user.customer_id, conversation_id), checkpointer=rt.saver)
                approval = customer_view(shown) if shown and shown["kind"] == "customer_confirmation" else None
            text = STAFF_WAITING_TEXT if row["status"] == "awaiting_staff" else row["last_text"]
            return {"conversation_id": conversation_id, "status": row["status"], "text": text, "approval": approval,
                    "updated_at": row["updated_at"]}
        return await anyio.to_thread.run_sync(read)

    @app.post("/conversations/{conversation_id}/confirm")
    async def confirm(conversation_id: str, body: ConfirmBody, request: Request, user: User = Depends(customer_user)):
        rt = rt_of(request)
        if not re.match(CONVERSATION_ID, conversation_id):
            raise ApiError(404, "NOT_FOUND", "There is no such conversation.")
        throttle(request, user)
        future = await start_work(rt, partial(confirm_work, rt, user, conversation_id, body, tracer_for(settings)))
        return await finish_work(rt, future, conversation_id)

    @app.get("/approvals/pending")
    async def approvals_pending(request: Request, staff: User = Depends(staff_user)):
        throttle(request, staff)

        def read():
            conn = get_connection(settings.db_path)
            try:
                return [approval_row_view(row) for row in store.pending_approvals(conn)]
            finally:
                conn.close()
        return {"approvals": await anyio.to_thread.run_sync(read)}

    @app.post("/approvals/{approval_id}/decision")
    async def approval_decision(approval_id: int, body: DecisionBody, request: Request, staff: User = Depends(staff_user)):
        rt = rt_of(request)
        throttle(request, staff)
        future = await start_work(rt, partial(decision_work, rt, staff, approval_id, body, tracer_for(settings)))
        return await finish_work(rt, future)

    # ----- health -----

    @app.get("/live")
    async def live():
        """The process is up. Nothing else is checked: use this for 'restart it if it stops answering'."""
        return {"status": "ok"}

    @app.get("/health")
    async def health(request: Request):
        """Can it do its job? Database, the saved-conversations file, and the model. 503 when any of them fails."""
        rt = rt_of(request)

        def check_database():
            conn = get_connection(settings.db_path)
            try:
                conn.execute("SELECT 1 FROM api_users LIMIT 1").fetchall()
                conn.execute("SELECT 1 FROM customers LIMIT 1").fetchall()
            finally:
                conn.close()
            return {}

        def check_checkpoints():
            rt.saver.get_tuple({"configurable": {"thread_id": "health-check"}})
            return {}

        def check_model():
            cached = rt.health_cache.get("model")
            now = time.monotonic()
            if cached and now - cached[0] < settings.health_model_ttl_seconds:
                return cached[1]
            result = (settings.model_check or default_model_check)()
            rt.health_cache["model"] = (now, result if isinstance(result, dict) else {})
            return rt.health_cache["model"][1]

        async def run(function):
            try:
                detail = await asyncio.wait_for(anyio.to_thread.run_sync(function), settings.health_timeout_seconds)
                return {"ok": True, **(detail or {})}
            except asyncio.TimeoutError:
                return {"ok": False, "problem": "timed out"}
            except Exception as exc:
                return {"ok": False, "problem": describe_failure(exc)}

        names = ("database", "checkpoints", "model")
        results = await asyncio.gather(run(check_database), run(check_checkpoints), run(check_model))
        checks = dict(zip(names, results))
        healthy = all(c["ok"] for c in checks.values())
        return JSONResponse({"status": "ok" if healthy else "degraded", "checks": checks}, status_code=200 if healthy else 503)

    return app
