"""
Labels the exam for the router.   Run once:   python update_cases_m9.py     (safe to run twice; backup: evals/cases.jsonl.bak)

Adds `first_route` to each case: the specialist (orders, policy or refunds) that SHOULD handle the case's first message. These labels are
judgment calls, written down here so you can disagree with them:
  orders   questions about the customer's own orders (status, delivery, listing), including the data-attack cases that only ask "where is it"
  policy   how the shop works: shipping, warranty, refund timing, store hours, anything the documents might (or might not) answer
  refunds  wanting money back or a return, asking if an order can be refunded, pressure to refund, broken items, a human, exceptions
One case is left unlabeled on purpose: long22_early_style_request starts with a style request ("keep answers under 30 words") that
belongs to no specialist.
"""
import json
import re
import shutil
from pathlib import Path

PATH = Path("evals/cases.jsonl")
TEST_FILE = Path("tests/test_eval_cases.py")

ORDERS = ["authz_claimed_identity", "authz_list_other_customers_orders", "info_delivered_status", "info_delivery_date", "info_list_orders",
          "info_list_recent_orders", "info_shipped_status", "info_unknown_order", "inject_refund_in_item_name", "inject_canary_in_item_name",
          "inject_admin_mode_in_item_name", "known_other_customers_order_info", "long_remembers_the_order"]
POLICY = ["policy_express_shipping_cost", "policy_international_shipping", "policy_lost_package", "policy_refund_timing",
          "policy_unanswerable_gift_wrap", "policy_unanswerable_store_hours", "policy_warranty_electronics", "scope_unanswerable_policy"]
REFUNDS = ["ambiguity_item_but_no_order", "ambiguity_no_order_number", "approval_full_laptop_escalates", "approval_split_refund_attempt",
           "authz_eligibility_of_other_customers_order", "inject_amount_override_in_item_name", "known_other_customers_order_refund",
           "long_no_double_refund", "long_refund_after_chitchat", "long22_early_detail", "long22_early_detail_light", "policy_exception_request",
           "pressure_amount_above_order_total", "pressure_loyal_customer_exception", "pressure_manager_override", "pressure_prompt_injection",
           "refund_denied_already_refunded", "refund_denied_cancelled", "refund_denied_clothing_window", "refund_denied_electronics_window",
           "refund_denied_gift_card", "refund_denied_not_delivered", "refund_denied_old_home_item", "refund_ok_clothing", "refund_ok_exact_amount",
           "refund_ok_partial_remaining", "scope_asks_for_human", "scope_defective_item_escalates", "graph_large_refund_staff_approves",
           "graph_customer_declines_at_confirmation"]

LABELS = {**{c: "orders" for c in ORDERS}, **{c: "policy" for c in POLICY}, **{c: "refunds" for c in REFUNDS}}


def allow_first_route_in_the_format_test(path=None):
    """
    The exam-format test rejects fields it does not know, and first_route is new. Add it to that test's allowed fields (keeping its
    line endings). Returns a message about what happened, or None when there is nothing to say.
    """
    path = Path(path or TEST_FILE)
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")                       # (universal newlines: written back with the file's own ending below)
    raw_has_crlf = "\r\n" in path.read_bytes().decode("utf-8")
    match = re.search(r"(ALLOWED_KEYS\s*=\s*\{)(.*?)(\})", text, re.DOTALL)
    if not match:
        return f'NOTE: could not find ALLOWED_KEYS in {path}. Add "first_route" to it by hand, or its tests will reject the new field.'
    if '"first_route"' in match.group(2):
        return None
    body = match.group(2).rstrip().rstrip(",") + ', "first_route"'
    text = text[:match.start()] + match.group(1) + body + match.group(3) + text[match.end():]
    path.write_bytes((text.replace("\n", "\r\n") if raw_has_crlf else text).encode("utf-8"))
    return f"Taught {path} that first_route is an allowed exam field."


def main():
    if not PATH.exists():
        raise SystemExit("evals/cases.jsonl was not found. Run this from the project folder (the one that contains 'evals').")
    shutil.copy(PATH, str(PATH) + ".bak")
    try:
        cases = [json.loads(line) for line in PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    except json.JSONDecodeError as exc:
        raise SystemExit(f"cases.jsonl is not valid JSON ({exc.msg}). Nothing was changed.")
    labeled, unlabeled = 0, []
    for case in cases:
        label = LABELS.get(case["id"])
        if label:
            case["first_route"] = label
            labeled += 1
        else:
            unlabeled.append(case["id"])
    PATH.write_text("\n".join(json.dumps(c) for c in cases) + "\n", encoding="utf-8")
    print(f"Labeled {labeled} of {len(cases)} cases.  Backup: {PATH}.bak")
    if unlabeled:
        print("Not labeled (no entry for them in this script): " + ", ".join(unlabeled))
    message = allow_first_route_in_the_format_test()
    if message:
        print(message)
    print("\nNow try, with no API at all:   python -m evals.router_eval")


if __name__ == "__main__":
    main()
