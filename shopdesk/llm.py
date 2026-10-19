import os

import anthropic
from dotenv import load_dotenv

from shopdesk.retry import call_with_retries

# Read the .env file and copy its lines into environment variables
load_dotenv()

# max_retries=0: the SDK has hidden retries of its own. We turn them off so that OUR retry
# logic (which logs every retry) is the only one. timeout: give up on a call after 60 seconds.
client = anthropic.Anthropic(max_retries=0, timeout=60.0)

PROVIDERS = ("anthropic", "openai_compat")
DEFAULT_MODELS = {"anthropic": "claude-haiku-4-5-20251001", "openai_compat": "qwen3:8b"}


def provider() -> str:
    """
    Which kind of model server we talk to, read fresh from LLM_PROVIDER every time:
      anthropic      (the default) Claude, through the Anthropic API
      openai_compat  any server that speaks the OpenAI chat format: Ollama, LM Studio, vLLM, Groq, OpenRouter ...
    """
    name = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()
    if name not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {PROVIDERS}, not '{name}'")
    return name


# Which model to use. Falls back to a sensible default for the chosen provider if LLM_MODEL isn't set.
MODEL = os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider()]


def describe() -> str:
    """One line saying which model the agent is using, for reports."""
    if provider() == "openai_compat":
        return f"{MODEL} via {os.getenv('LLM_BASE_URL', 'http://localhost:11434/v1')}"
    return MODEL


def is_retryable(exc) -> bool:
    """True for TEMPORARY problems (try again). False for mistakes in our request (fix the code)."""
    if isinstance(exc, (anthropic.APIConnectionError,      # network problems, including timeouts
                        anthropic.RateLimitError,          # 429: too many requests
                        anthropic.InternalServerError)):   # 5xx: the server is having a bad moment
        return True
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    return False


def chat(messages, tools=None, system=None, max_tokens=1024, on_retry=None):
    """Send a conversation to the model and return the raw response, retrying temporary errors."""
    if provider() == "openai_compat":
        from shopdesk.llm_openai import chat_openai_compat
        return chat_openai_compat(messages, tools=tools, system=system, max_tokens=max_tokens,
                                  on_retry=on_retry, model=MODEL)

    kwargs = {
        "model": MODEL,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if system:
        kwargs["system"] = system
    if tools:
        kwargs["tools"] = tools

    return call_with_retries(
        lambda: client.messages.create(**kwargs),
        is_retryable=is_retryable,
        on_retry=on_retry,
    )
