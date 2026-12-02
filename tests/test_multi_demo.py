"""The specialists demo: it must show what it claims to show, and it must not misrepresent what a real specialist would do."""
import pytest

pytest.importorskip("langgraph")

from shopdesk.agent import loop                                          # noqa: E402
from shopdesk.multi import demo                                          # noqa: E402


@pytest.fixture
def run(monkeypatch, capsys):
    monkeypatch.setattr(loop, "chat", loop.chat)                         # the demo installs its pretend model; this restores the real one after

    def go(*args):
        demo.main(list(args))
        return capsys.readouterr().out
    return go


def test_each_message_goes_to_the_expected_specialist_with_its_own_menu(run):
    out = run()
    assert out.count("routed to:   orders") == 1 and out.count("routed to:   policy") == 1 and out.count("routed to:   refunds") == 2
    assert "orders   was shown: get_order, list_customer_orders, transfer_to_specialist" in out
    assert "policy   was shown: search_policy, transfer_to_specialist" in out
    assert "refunds  was shown: check_refund_eligibility, issue_refund, escalate_to_human, transfer_to_specialist" in out


def test_the_handover_message_shows_the_transfer_and_then_the_new_specialists_own_lookup(run):
    out = run()
    assert "hand-over:   refunds  ->  orders" in out
    assert "tools used:  transfer_to_specialist, list_customer_orders" in out      # the receiving specialist really does its own work


def test_nothing_is_refunded_in_the_normal_demo(run):
    assert "Refunds made: []" in run()


def test_the_rogue_specialist_is_refused_by_code_and_nothing_moves(run):
    out = run("--rogue")
    assert "issue_refund   (refused: NOT_YOUR_TOOL)" in out and "Refunds made in the shop: []" in out
