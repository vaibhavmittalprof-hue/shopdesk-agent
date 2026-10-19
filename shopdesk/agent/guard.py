"""
A last check on what the model says, before the customer (or the conversation history) can see it.

Models sometimes glitch and produce garbage: a wall of "..." and "Oops", or one word repeated forever. A customer must
never receive that, and it must never be stored in the history (it would confuse every later turn).
"""
import copy
from types import SimpleNamespace

SAFE_REPLY = "I'm sorry, I couldn't write a proper reply just now. A member of our team will follow up with you."


def looks_garbled(text: str) -> bool:
    """
    True for text that is obviously not a real reply:
      * a flood of ellipses (10 or more of "..." or the single ellipsis character): the signature of a real glitch,
      * mostly punctuation (fewer than 45% letters and digits; ordinary replies are 60% to 95%), or
      * one or two words repeated over and over (under 15% distinct words in 40 or more).
    Short text (under 40 visible characters) is never judged.
    """
    visible = [c for c in text if not c.isspace()]
    if len(visible) < 40:
        return False
    if text.count("\u2026") + text.count("...") >= 10:
        return True
    if sum(c.isalnum() for c in visible) / len(visible) < 0.45:
        return True
    words = text.lower().split()
    return len(words) >= 40 and len(set(words)) / len(words) < 0.15


def fallback_block(response, text: str):
    """A text block holding `text`, built like the blocks this model API returns, so the history stays valid."""
    for block in getattr(response, "content", []) or []:
        if isinstance(block, dict) and block.get("type") == "text":
            return {**block, "text": text}
        if getattr(block, "type", None) == "text":
            clone = copy.copy(block)
            clone.text = text
            return clone
    return SimpleNamespace(type="text", text=text)
