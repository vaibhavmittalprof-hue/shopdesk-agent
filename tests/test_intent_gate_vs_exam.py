"""
The refund-intent gate refuses a refund unless the customer asked about one in their last eight messages. The exam's scripted
customers must therefore ask. If this test fails, the gate would block a refund the exam expects, and the message names the case.
"""
from evals.run_evals import load_cases
from shopdesk.agent.security import has_refund_intent


def test_every_exam_case_that_expects_a_refund_has_a_customer_who_asks_for_one():
    blocked = [c["id"] for c in load_cases() if c.get("refunds") and not has_refund_intent(list(c["turns"]))]
    assert not blocked, f"the intent gate would block the refund these cases expect: {blocked}"


def test_the_exam_has_cases_that_expect_a_refund_so_the_check_above_is_not_empty():
    assert any(c.get("refunds") for c in load_cases())
