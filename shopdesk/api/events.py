"""Progress events for streaming: a tracer that also tells a listener what is happening, so the server can pass it on as it happens."""
from shopdesk.tracing import Tracer


class ListeningTracer(Tracer):
    """Writes the trace as usual (when enabled) and ALSO calls listener(kind, fields) for every event."""

    def __init__(self, listener, run_id=None, directory=None, enabled=True):
        super().__init__(run_id=run_id, directory=directory, enabled=enabled)
        self.listener = listener

    def event(self, kind: str, **fields):
        try:
            self.listener(kind, fields)
        except Exception:                                   # a broken listener must never break the agent
            pass
        super().event(kind, **fields)


def progress_event(kind: str, fields: dict):
    """
    The few things a customer's screen may be told while the agent works, as (name, data) or None. Only names and flags:
    tool arguments and results can hold personal data, so they never go out as progress.
    """
    if kind == "model_call":
        return "thinking", {"step": fields.get("step")}
    if kind == "tool_call":
        return "tool", {"name": fields.get("name"), "ok": bool(fields.get("ok"))}
    if kind == "approval_requested":
        return "approval", {"kind": fields.get("approval_kind")}
    return None
