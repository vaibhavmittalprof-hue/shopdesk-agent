"""
Remove personal data from text before it is written to a trace file.

This is a SAFETY NET, not a guarantee. It catches the patterns that are easy to recognise
(emails, phone numbers, card numbers, social-security-style numbers). It does NOT catch names or street
addresses. Never rely on it alone for real customer data.
"""
import re

# The lookbehind lets a match start only at the beginning of a run of letters and digits, so a long run with no "@"
# is scanned once instead of once per character (which took 27 seconds on a 200,000-character message).
EMAIL = re.compile(r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")        # 13 to 19 digits, optional spaces or hyphens
PHONE = re.compile(
    r"(?<![\w.-])(?:"
    r"\+\d{1,3}[ .-]?(?:\(\d{1,4}\)[ .-]?)?\d{1,5}(?:[ .-]?\d{2,5}){1,4}"          # +91 98765 43210, +1 (415) 555-0123
    r"|\(\d{2,4}\)[ .-]?\d{3,4}[ .-]?\d{3,4}"                                       # (415) 555-0123
    r"|\d{3}[ .-]\d{3}[ .-]\d{4}"                                                   # 415-555-0123
    r"|\d{10}"                                                                      # 9876543210
    r")(?![\w-])"
)

# Parts of a trace entry that are structure, not content (timestamps and ids contain digit runs that are not phone numbers).
STRUCTURAL_KEYS = {"ts", "run_id", "event", "step", "model", "stop_reason", "request_id", "tool_use_id", "name"}


def luhn_ok(digits: str) -> bool:
    """The check that real card numbers pass (it weeds out ordinary long numbers)."""
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 1:
            value = value * 2 - 9 if value * 2 > 9 else value * 2
        total += value
    return total % 10 == 0


def _mask_card(match):
    digits = re.sub(r"\D", "", match.group())
    return "[card]" if 13 <= len(digits) <= 19 and luhn_ok(digits) else match.group()


def redact(text: str) -> str:
    text = EMAIL.sub("[email]", text)
    text = SSN.sub("[ssn]", text)
    text = CARD.sub(_mask_card, text)
    return PHONE.sub("[phone]", text)


def redact_data(value, skip_keys=()):
    """Redact every string inside nested dicts and lists. Keys in skip_keys (at any level) are left alone."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: (v if k in skip_keys else redact_data(v, skip_keys)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_data(v, skip_keys) for v in value]
    return value
