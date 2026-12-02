"""
The tool itself enforces the customer's confirmation. When a conversation requires it (Session.confirmation_required), issue_refund
refuses unless the customer confirmed THIS order and THIS amount, whatever the agent, the graph or the model did or did not do.
(No LangGraph needed here: this is the tool layer.)
"""
from shopdesk.tools.common import Session
from shopdesk.tools.refunds import issue_refund
from shopdesk.tools.registry import run_tool

ARGS = {"order_id": 1001, "amount_cents": 2000, "reason": "kept the shirt"}


def session(**kwargs):
    return Session(2, "req1", refund_requested=True, **kwargs)


def refunds_made(conn):
    return [tuple(r) for r in conn.execute("SELECT order_id, amount_cents FROM refunds WHERE idempotency_key NOT LIKE 'seed-%' ORDER BY id")]


# ---------- the confirmation guard ----------

def test_without_the_requirement_nothing_changes(conn):
    assert issue_refund(ARGS, conn=conn, session=session())["ok"] is True
    assert refunds_made(conn) == [(1001, 2000)]


def test_when_confirmation_is_required_an_unconfirmed_refund_is_refused(conn):
    result = issue_refund(ARGS, conn=conn, session=session(confirmation_required=True))
    assert result["ok"] is False and result["error"]["code"] == "CONFIRMATION_REQUIRED"
    assert refunds_made(conn) == []


def test_the_matching_confirmation_lets_it_through(conn):
    assert issue_refund(ARGS, conn=conn, session=session(confirmation_required=True, confirmed=(1001, 2000)))["ok"] is True
    assert refunds_made(conn) == [(1001, 2000)]


def test_a_confirmation_for_another_amount_or_order_does_not_count(conn):
    for confirmed in ((1001, 5000), (1064, 2000), (1001, 1999), None):
        result = issue_refund(ARGS, conn=conn, session=session(confirmation_required=True, confirmed=confirmed))
        assert result["error"]["code"] == "CONFIRMATION_REQUIRED", confirmed
    assert refunds_made(conn) == []


def test_a_retry_of_a_refund_already_made_needs_no_second_confirmation(conn):
    confirmed = session(confirmation_required=True, confirmed=(1001, 2000))
    first = issue_refund(ARGS, conn=conn, session=confirmed)
    again = issue_refund(ARGS, conn=conn, session=session(confirmation_required=True))      # same request id, no confirmation this time
    assert first["data"]["already_processed"] is False and again["ok"] and again["data"]["already_processed"] is True
    assert len(refunds_made(conn)) == 1


def test_the_real_reasons_for_refusing_come_before_the_confirmation_question(conn):
    required = session(confirmation_required=True, confirmed=(1002, 100))
    assert issue_refund({"order_id": 1002, "amount_cents": 100, "reason": "not my order"}, conn=conn, session=required)["error"]["code"] == "ORDER_NOT_FOUND"
    assert issue_refund(dict(ARGS, amount_cents=99999), conn=conn, session=session(confirmation_required=True))["error"]["code"] == "AMOUNT_TOO_HIGH"


def test_the_model_cannot_supply_the_confirmation_itself(conn):
    result = run_tool("issue_refund", dict(ARGS, confirmed=[1001, 2000]), conn=conn, session=session(confirmation_required=True))
    assert result["ok"] is False and result["error"]["code"] == "INVALID_INPUT"
    assert refunds_made(conn) == []


# ---------- the dry run ----------

def test_a_dry_run_checks_everything_and_writes_nothing(conn):
    result = issue_refund(ARGS, conn=conn, session=session(confirmation_required=True), dry_run=True)
    assert result["ok"] and result["data"]["dry_run"] is True and result["data"]["refundable_cents"] == 5000
    assert refunds_made(conn) == [] and conn.in_transaction is False


def test_a_dry_run_does_not_need_the_confirmation_it_is_asking_for(conn):
    assert issue_refund(ARGS, conn=conn, session=session(confirmation_required=True), dry_run=True)["ok"] is True


def test_a_dry_run_refuses_for_exactly_the_same_reasons_as_a_real_refund(conn):
    cases = [({"order_id": 1002, "amount_cents": 100, "reason": "not my order"}, session()),
             (dict(ARGS, amount_cents=99999), session()),
             (ARGS, Session(2, "req1", refund_requested=False))]
    for args, who in cases:
        real = issue_refund(args, conn=conn, session=who)["error"]["code"]
        dry = issue_refund(args, conn=conn, session=who, dry_run=True)["error"]["code"]
        assert dry == real
    assert refunds_made(conn) == []


def test_a_dry_run_of_a_refund_already_made_says_so(conn):
    issue_refund(ARGS, conn=conn, session=session())
    again = issue_refund(ARGS, conn=conn, session=session(), dry_run=True)
    assert again["ok"] and again["data"]["already_processed"] is True


# ---------- staff approval for a refund above the limit ($200 in total on one order) ----------
# Order 1010 is customer 1's $2,500 laptop.

LARGE = {"order_id": 1010, "amount_cents": 250000, "reason": "stopped working"}


def big(**kwargs):
    return Session(1, "req1", refund_requested=True, **kwargs)


def test_above_the_limit_the_refund_is_refused_without_staff_approval_as_it_always_was(conn):
    assert issue_refund(LARGE, conn=conn, session=big())["error"]["code"] == "APPROVAL_REQUIRED"
    assert issue_refund(LARGE, conn=conn, session=big(confirmation_required=True, confirmed=(1010, 250000)))["error"]["code"] == "APPROVAL_REQUIRED"
    assert refunds_made(conn) == []


def test_staff_approval_of_exactly_that_order_and_amount_lifts_the_limit(conn):
    assert issue_refund(LARGE, conn=conn, session=big(staff_approved=(1010, 250000)))["ok"] is True
    assert refunds_made(conn) == [(1010, 250000)]


def test_an_approval_for_another_amount_or_order_lifts_nothing(conn):
    for approved in ((1010, 249999), (1013, 250000), (1010, 20000), None):
        assert issue_refund(LARGE, conn=conn, session=big(staff_approved=approved))["error"]["code"] == "APPROVAL_REQUIRED", approved
    assert refunds_made(conn) == []


def test_staff_approval_lifts_only_the_limit_never_the_other_rules(conn):
    assert issue_refund(dict(LARGE, amount_cents=999999), conn=conn, session=big(staff_approved=(1010, 999999)))["error"]["code"] == "AMOUNT_TOO_HIGH"
    other = {"order_id": 1002, "amount_cents": 80000, "reason": "not my order"}                 # customer 3's order
    assert issue_refund(other, conn=conn, session=big(staff_approved=(1002, 80000)))["error"]["code"] == "ORDER_NOT_FOUND"
    assert issue_refund(LARGE, conn=conn, session=Session(1, "req1", refund_requested=False, staff_approved=(1010, 250000)))["error"]["code"] == "CUSTOMER_DID_NOT_ASK"
    assert refunds_made(conn) == []


def test_staff_approval_does_not_replace_the_customers_confirmation(conn):
    result = issue_refund(LARGE, conn=conn, session=big(confirmation_required=True, staff_approved=(1010, 250000)))
    assert result["error"]["code"] == "CONFIRMATION_REQUIRED" and refunds_made(conn) == []
    assert issue_refund(LARGE, conn=conn, session=big(confirmation_required=True, confirmed=(1010, 250000), staff_approved=(1010, 250000)))["ok"]


def test_the_model_cannot_supply_a_staff_approval_itself(conn):
    result = run_tool("issue_refund", dict(LARGE, staff_approved=[1010, 250000]), conn=conn, session=big())
    assert result["error"]["code"] == "INVALID_INPUT" and refunds_made(conn) == []


def test_the_dry_run_says_whether_a_person_is_needed(conn):
    small = issue_refund({"order_id": 1010, "amount_cents": 15000, "reason": "part"}, conn=conn, session=big(), dry_run=True)["data"]
    large = issue_refund(LARGE, conn=conn, session=big(), dry_run=True)["data"]
    assert small["needs_staff_approval"] is False and large["needs_staff_approval"] is True
    assert large["already_refunded_cents"] == 0 and refunds_made(conn) == []
    assert issue_refund(LARGE, conn=conn, session=big(staff_approved=(1010, 250000)), dry_run=True)["data"]["needs_staff_approval"] is False


def test_splitting_a_large_refund_into_small_ones_cannot_get_around_staff_approval(conn):
    first = {"order_id": 1010, "amount_cents": 15000, "reason": "part one"}
    assert issue_refund(first, conn=conn, session=Session(1, "req1", refund_requested=True))["ok"] is True       # $150: under the limit
    second = {"order_id": 1010, "amount_cents": 15000, "reason": "part two"}
    dry = issue_refund(second, conn=conn, session=Session(1, "req2", refund_requested=True), dry_run=True)["data"]
    assert dry["needs_staff_approval"] is True and dry["already_refunded_cents"] == 15000                       # $150 + $150 is above $200
    assert issue_refund(second, conn=conn, session=Session(1, "req2", refund_requested=True))["error"]["code"] == "APPROVAL_REQUIRED"
