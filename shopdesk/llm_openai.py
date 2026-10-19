"""
Talk to any "OpenAI-compatible" chat server (Ollama, LM Studio, llama.cpp, vLLM, Groq, OpenRouter, ...)
while the rest of the agent keeps speaking the Anthropic message format it already uses.

Our agent sends:  messages with content blocks (text / tool_use / tool_result), tools with "input_schema".
These servers want: messages with "tool_calls" and role "tool", tools wrapped as {"type": "function", ...}.
This file translates in both directions. Nothing else in the project knows the difference.
"""
import json
import os
import re
import secrets
import time
from types import SimpleNamespace

import httpx

from shopdesk.retry import call_with_retries, retry_after_seconds

DEFAULT_BASE_URL = "http://localhost:11434/v1"          # Ollama's address on your own computer
DEFAULT_MODEL = "qwen3:8b"
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLMServerError(Exception):
    """The server answered with an error status (4xx / 5xx). The message includes the server's own explanation."""

    def __init__(self, status_code, body, response=None):
        super().__init__(f"HTTP {status_code}: {body[:300]}")
        self.status_code, self.body, self.response = status_code, body, response


class LLMConnectionError(Exception):
    """We could not reach the server at all (not running? wrong address?)."""


class LLMTimeout(Exception):
    """The server did not answer in time (a slow local model?)."""


GIVE_UP_AFTER_SECONDS = 180      # if the server says "try again in more than 3 minutes", waiting here is pointless


def is_retryable_http(exc) -> bool:
    """Temporary problems are retried; our own mistakes are not."""
    if isinstance(exc, LLMConnectionError):
        return True
    if isinstance(exc, LLMServerError):
        if exc.status_code == 429 and (retry_after_seconds(exc) or 0) > GIVE_UP_AFTER_SECONDS:
            return False                  # a daily limit: retrying for minutes will not help
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    return False                          # a timeout would just time out again: not retried


_last_call = {"t": None}      # when the previous call started (used only for pacing)


def _pace(sleep=None, clock=None):
    """
    Free hosted tiers allow only so many tokens per minute. If LLM_MIN_SECONDS_BETWEEN_CALLS is set, wait
    until that many seconds have passed since the previous call, instead of being rejected and retrying.
    """
    gap = float(os.getenv("LLM_MIN_SECONDS_BETWEEN_CALLS", "0") or 0)
    sleep, clock = sleep or time.sleep, clock or time.monotonic
    now, last = clock(), _last_call["t"]
    if gap > 0 and last is not None and now - last < gap:
        sleep(gap - (now - last))
        now = clock()
    _last_call["t"] = now


def _get(block, name, default=None):
    """Blocks are plain dicts (our tool results) or objects (the model's replies)."""
    return block.get(name, default) if isinstance(block, dict) else getattr(block, name, default)


# ---------- our format -> the server's format ----------

def to_openai_tools(tools):
    return [{"type": "function",
             "function": {"name": t["name"], "description": t.get("description", ""),
                          "parameters": t.get("input_schema", {"type": "object", "properties": {}})}}
            for t in tools]


def to_openai_messages(messages, system=None):
    out = []
    if system:
        out.append({"role": "system", "content": system})
    for message in messages:
        role, content = message["role"], message["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
        elif role == "assistant":
            text = "".join(_get(b, "text", "") or "" for b in content if _get(b, "type") == "text")
            calls = [{"id": _get(b, "id"), "type": "function",
                      "function": {"name": _get(b, "name"), "arguments": json.dumps(_get(b, "input") or {})}}
                     for b in content if _get(b, "type") == "tool_use"]
            entry = {"role": "assistant", "content": text or None}
            if calls:
                entry["tool_calls"] = calls
            out.append(entry)
        else:                              # a user message made of blocks: the tool results we send back
            for block in content:
                if _get(block, "type") == "tool_result":
                    out.append({"role": "tool", "tool_call_id": _get(block, "tool_use_id"),
                                "content": str(_get(block, "content", ""))})
                elif _get(block, "type") == "text":
                    out.append({"role": "user", "content": _get(block, "text", "")})
    return out


# ---------- the server's format -> our format ----------

def from_openai_response(data, model):
    """Build an object that looks like the Anthropic response the agent loop expects."""
    choice = data["choices"][0]
    message = choice.get("message") or {}

    text = THINK_BLOCK.sub("", message.get("content") or "").strip()      # some models print their reasoning
    blocks = [SimpleNamespace(type="text", text=text)] if text else []

    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        raw = function.get("arguments")
        if isinstance(raw, dict):
            arguments = raw
        else:
            try:
                arguments = json.loads(raw) if raw else {}
            except ValueError:
                arguments = {"_unparsable_arguments": str(raw)[:200]}      # the tool will reject it, the model can retry
        if not isinstance(arguments, dict):
            arguments = {"_value": arguments}
        blocks.append(SimpleNamespace(type="tool_use", id=call.get("id") or f"call_{secrets.token_hex(4)}",
                                      name=function.get("name", ""), input=arguments))

    if any(b.type == "tool_use" for b in blocks):
        stop_reason = "tool_use"                                        # some servers say "stop" even with tool calls
    else:
        stop_reason = {"length": "max_tokens"}.get(choice.get("finish_reason"), "end_turn")

    usage = data.get("usage") or {}
    return SimpleNamespace(
        content=blocks, stop_reason=stop_reason, model=data.get("model") or model,
        usage=SimpleNamespace(input_tokens=usage.get("prompt_tokens", 0) or 0,
                              output_tokens=usage.get("completion_tokens", 0) or 0))


# ---------- the call itself ----------

def chat_openai_compat(messages, tools=None, system=None, max_tokens=None, on_retry=None, model=None,
                       transport=None, sleep=None, clock=None):
    """
    Settings (all optional, read from the environment / .env every call):
      LLM_BASE_URL    default http://localhost:11434/v1  (Ollama)
      LLM_API_KEY     default "ollama" (local servers ignore it; hosted ones need a real key)
      LLM_MODEL       e.g. qwen3:8b
      LLM_TEMPERATURE default 0.2  (low = more dependable tool calls)
      LLM_MAX_TOKENS  default 2048
      LLM_TIMEOUT     default 300 seconds (local models can be slow)
      LLM_EXTRA_BODY  JSON merged into the request, for server-specific options
    For rate-limited free tiers:
      LLM_MIN_SECONDS_BETWEEN_CALLS  default 0 (off): wait this long between calls so you are not rejected
      LLM_RETRY_ATTEMPTS             default 4: how many tries a temporary error gets
      LLM_RETRY_CAP_SECONDS          default 20: the longest single wait between tries (a rate limit may need ~60)
    """
    base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "ollama")
    timeout = float(os.getenv("LLM_TIMEOUT", "300"))

    body = {
        "model": model or os.getenv("LLM_MODEL", DEFAULT_MODEL),
        "messages": to_openai_messages(messages, system),
        "stream": False,
        "temperature": float(os.getenv("LLM_TEMPERATURE", "0.2")),
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS") or max(max_tokens or 0, 2048)),
    }
    if tools:
        body["tools"] = to_openai_tools(tools)
    extra = os.getenv("LLM_EXTRA_BODY")
    if extra:
        body.update(json.loads(extra))

    def send():
        try:
            with httpx.Client(timeout=timeout, transport=transport) as client:
                response = client.post(f"{base_url}/chat/completions", json=body,
                                       headers={"Authorization": f"Bearer {api_key}"})
        except httpx.ConnectError as exc:
            raise LLMConnectionError(f"cannot reach {base_url}: is the model server running? ({exc})") from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeout(f"no answer within {timeout:.0f} s: a slow model? raise LLM_TIMEOUT") from exc
        if response.status_code >= 400:
            raise LLMServerError(response.status_code, response.text, response)
        return response.json()

    extra_args = {"sleep": sleep} if sleep is not None else {}
    _pace(sleep, clock)
    data = call_with_retries(send, is_retryable=is_retryable_http, on_retry=on_retry,
                             max_attempts=int(os.getenv("LLM_RETRY_ATTEMPTS", "4")),
                             cap=float(os.getenv("LLM_RETRY_CAP_SECONDS", "20")), **extra_args)
    return from_openai_response(data, body["model"])
