"""The deep health checks: not "is the process running" but "can it do its job right now"."""


def default_model_check() -> dict:
    """
    Ask the model server something cheap that needs a working key and a working connection: the token-count call, which does not
    run the model and costs nothing. Other providers (a local model server) are not probed.
    """
    from shopdesk import llm
    if llm.provider() != "anthropic":
        return {"checked": False, "detail": f"provider '{llm.provider()}' is not probed"}
    llm.client.messages.count_tokens(model=llm.MODEL, messages=[{"role": "user", "content": "ping"}])
    return {"checked": True, "model": llm.MODEL}


def describe_failure(exc: BaseException) -> str:
    """What went wrong, without the exception's own text (which can echo keys or addresses)."""
    status = getattr(exc, "status_code", None)
    return f"{type(exc).__name__}" + (f" (status {status})" if status else "")
