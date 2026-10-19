import json
import time

import pytest

from shopdesk.redact import STRUCTURAL_KEYS, luhn_ok, redact, redact_data
from shopdesk.tracing import Tracer


@pytest.mark.parametrize("text, expected", [
    ("write to anna.k@example.co.uk now", "write to [email] now"),
    ("A.B+tag@sub.example.com", "[email]"),
    ("call +91 98765 43210 please", "call [phone] please"),
    ("or +1 (415) 555-0123.", "or [phone]."),
    ("(415) 555-0123", "[phone]"),
    ("415-555-0123", "[phone]"),
    ("my number is 9876543210", "my number is [phone]"),
    ("ssn 123-45-6789", "ssn [ssn]"),
])
def test_personal_details_are_masked(text, expected):
    assert redact(text) == expected


@pytest.mark.parametrize("text", ["card 4111 1111 1111 1111 expires soon", "4111-1111-1111-1111", "4111111111111111"])
def test_real_looking_card_numbers_are_masked(text):
    assert "[card]" in redact(text) and "4111" not in redact(text)


def test_a_long_number_that_is_not_a_card_is_left_alone():
    assert redact("reference 4111 1111 1111 1112") == "reference 4111 1111 1111 1112"      # fails the Luhn check


@pytest.mark.parametrize("text", [
    "order 1001 was delivered", "total 20000 cents", "refund #3 of $50.00", "2026-09-25", "2026-10-13T19:20:55",
    "run 20261013-192055-a1b2c3", "ticket 7", "5 to 7 business days", "12345678901234567890",
])
def test_ordinary_numbers_are_not_mistaken_for_personal_data(text):
    assert redact(text) == text


def test_the_luhn_check():
    assert luhn_ok("4111111111111111") and luhn_ok("5500005555555559")
    assert not luhn_ok("4111111111111112")


def test_redacting_twice_changes_nothing_more():
    once = redact("mail a@b.com, call 415-555-0123, card 4111 1111 1111 1111")
    assert redact(once) == once == "mail [email], call [phone], card [card]"


def test_nested_data_is_redacted_everywhere_and_other_types_are_untouched():
    data = {"user": "I am a@b.com", "tools": [{"result": {"note": "call 415-555-0123", "cents": 5000, "ok": True}}], "none": None}
    assert redact_data(data) == {"user": "I am [email]", "tools": [{"result": {"note": "call [phone]", "cents": 5000, "ok": True}}], "none": None}


def test_structural_keys_are_skipped():
    data = {"run_id": "9876543210", "ts": "9876543210", "text": "9876543210"}
    assert redact_data(data, STRUCTURAL_KEYS) == {"run_id": "9876543210", "ts": "9876543210", "text": "[phone]"}


HOSTILE = {                      # short names: pytest turns the parameters into the test's name, and a long one breaks Windows
    "long-run-of-letters": "a" * 300_000,
    "long-run-of-digits": "9" * 300_000,
    "digits-separated-by-spaces": "1 " * 150_000,
    "hyphens-and-dots": "-." * 150_000,
    "many-at-signs": "a@" * 100_000,
    "long-fake-domain": "a@b" + ".cc" * 50_000 + "1",
    "mixed": "1 " * 50_000 + "-" * 50_000 + "9" * 100_000,
}


@pytest.mark.parametrize("name", list(HOSTILE))
def test_a_hostile_long_input_does_not_hang(name):
    started = time.time()
    redact(HOSTILE[name])
    assert time.time() - started < 2, f"too slow on: {name}"


def test_emails_in_the_middle_of_long_text_are_still_found():
    assert redact("x" * 5000 + " mail anna@example.com " + "y" * 5000).count("[email]") == 1


# ---------- the tracer ----------

def read(tracer):
    return [json.loads(line) for line in tracer.path.read_text().splitlines()]


def test_the_trace_file_never_contains_personal_data(tmp_path):
    tracer = Tracer(run_id="r1", directory=tmp_path)
    tracer.event("run_start", user_message="Hi, I'm anna.k@example.com, phone 415-555-0123, card 4111 1111 1111 1111")
    tracer.event("tool_call", name="get_order", result={"ok": True, "data": {"note": "reach me on +91 98765 43210"}})
    raw = tracer.path.read_text()
    for secret in ("anna.k@example.com", "415-555-0123", "4111 1111", "98765 43210"):
        assert secret not in raw
    first, second = read(tracer)
    assert "[email]" in first["user_message"] and "[phone]" in first["user_message"] and "[card]" in first["user_message"]
    assert "[phone]" in second["result"]["data"]["note"]


def test_the_trace_keeps_its_structure_and_ids(tmp_path):
    tracer = Tracer(run_id="20261013-192055-a1b2c3", directory=tmp_path)
    tracer.event("model_call", step=2, input_tokens=2807, name="get_order", tool_use_id="toolu_0123456789")
    entry = read(tracer)[0]
    assert entry["run_id"] == "20261013-192055-a1b2c3" and entry["event"] == "model_call" and entry["step"] == 2
    assert entry["input_tokens"] == 2807 and entry["tool_use_id"] == "toolu_0123456789" and entry["ts"][:2] == "20"
