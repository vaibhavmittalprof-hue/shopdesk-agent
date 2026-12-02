"""
The demo. Two tests run it the way a person does, with every command a SEPARATE program (slow, so only two); the rest run in this
program and check the messages and the edge cases.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

from shopdesk.agent import loop                                          # noqa: E402
from shopdesk.graph import demo as demo_module                           # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def separate_program(folder, *args):
    result = subprocess.run([sys.executable, "-m", "shopdesk.graph.demo", *args], cwd=folder, capture_output=True, text=True,
                            env={**os.environ, "PYTHONPATH": str(REPO)}, timeout=120)
    return result.returncode, result.stdout + result.stderr


@pytest.fixture
def here(monkeypatch, tmp_path, capsys):
    """Run demo commands in this program, in a clean folder, without leaving the demo's pretend model installed afterwards."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(loop, "chat", loop.chat)                       # restored at the end of the test

    def run(*args):
        try:
            demo_module.main(list(args))
            code = 0
        except SystemExit as exc:
            code = 1
            print(exc.code)                                            # what a person would see on the screen
        return code, capsys.readouterr().out
    return run


# ---------- as a person runs it: separate programs ----------

def test_start_pauses_with_nothing_refunded_then_a_new_program_approves(tmp_path):
    code, out = separate_program(tmp_path, "start")
    assert code == 0 and "Refund $20.00 on order 1001?" in out and "Refunds in the shop right now: []" in out
    code, out = separate_program(tmp_path, "approve")
    assert code == 0 and "A NEW program started" in out and "Refunds in the shop now: [(1001, 2000)]" in out and "has been issued" in out


def test_a_large_refund_needs_the_customer_then_staff_each_in_a_separate_program(tmp_path):
    _, out = separate_program(tmp_path, "start", "--large")
    assert "decided to refund $2500.00 on order 1010" in out and "WHAT THE CUSTOMER SEES" in out
    _, out = separate_program(tmp_path, "approve")
    assert "The customer says: YES" in out and "WHAT STAFF SEE" in out and "Refunds in the shop right now: []" in out
    _, out = separate_program(tmp_path, "approve", "--by", "staff:anna")
    assert "A staff member (staff:anna) says: YES" in out and "Refunds in the shop now: [(1010, 250000)]" in out


# ---------- the details, in this program ----------

def test_status_reads_only_the_save_file(here):
    here("start")
    code, out = here("status")
    assert code == 0 and 'Waiting for an answer: "Refund $20.00 on order 1001?' in out and "Refunds in the shop: []" in out


def test_a_no_moves_no_money(here):
    here("start")
    code, out = here("decline")
    assert code == 0 and "DECLINED_BY_CUSTOMER" in out and "Refunds in the shop now: []" in out


def test_answering_twice_or_before_starting_is_a_friendly_message_not_a_crash(here):
    for command in ("approve", "decline", "status"):
        code, out = here(command)
        assert code != 0 and "Run:  python -m shopdesk.graph.demo start" in out
    here("start")
    here("approve")
    code, out = here("approve")
    assert code != 0 and "already answered" in out


def test_starting_again_begins_from_a_clean_shop(here):
    here("start")
    here("approve")
    _, out = here("start")
    assert "Refunds in the shop right now: []" in out


def test_no_command_prints_the_help(here):
    code, out = here()
    assert code == 0 and "SEE THE PAUSE" in out


def test_the_fooled_demo_shows_the_customer_the_real_amount_and_a_no_moves_no_money(here):
    _, out = here("start", "--fooled")
    assert "decided to refund $50.00" in out and "Refund $50.00 on order 1001?" in out and "Refunds in the shop right now: []" in out
    _, out = here("decline")
    assert "DECLINED_BY_CUSTOMER" in out and "Refunds in the shop now: []" in out


def test_the_staff_question_cannot_be_answered_without_a_staff_name_and_stays_waiting(here):
    here("start", "--large")
    here("approve")
    for extra in ((), ("--by", "customer"), ("--by", "staff:"), ("--by", "anna")):
        code, out = here("approve", *extra)
        assert code != 0 and "This question is for STAFF" in out
    _, out = here("status")
    assert "(a staff approval)" in out and "Refunds in the shop: []" in out                       # still waiting, still nothing refunded


def test_staff_can_say_no_and_nothing_is_refunded(here):
    here("start", "--large")
    here("approve")
    _, out = here("decline", "--by", "staff:anna")
    assert "A staff member (staff:anna) says: NO" in out and "DECLINED_BY_STAFF" in out and "Refunds in the shop now: []" in out


def test_a_customers_no_on_a_large_refund_never_reaches_staff(here):
    here("start", "--large")
    _, out = here("decline")
    assert "DECLINED_BY_CUSTOMER" in out and "WHAT STAFF SEE" not in out


def test_the_staff_screen_is_wrapped_and_readable(here):
    here("start", "--large")
    _, out = here("approve")
    box = [line for line in out.splitlines() if line.startswith("   |")]
    assert box and len({len(line) for line in box}) == 1                                          # every line of the box has the same width
