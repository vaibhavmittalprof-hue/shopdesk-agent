"""
Choosing the specialist for a customer message. Two routers, so they can be measured against each other:

    rules   plain code: no model call, no cost, no surprises, and exactly as brittle as its keyword lists
    llm     one small model call that answers a single word

Both remember the previous specialist, so a short reply ("Yes, go ahead.") stays with the specialist who just asked.
"""
import re

from shopdesk.agent import loop

ROUTES = ("orders", "policy", "refunds")

FOLLOW_UP = re.compile(r"^\s*(yes|yeah|yep|yup|ok|okay|sure|no|nope|thanks|thank you|go ahead|please do|do it|correct|confirm|that's all)\b")
REFUND = re.compile(r"\b(refund\w*|reimburs\w*|return(?:s|ed|ing)?|money back|back my money|(?:want|need|get|give)\b.{0,25}\bback)\b")
HUMAN = re.compile(r"\b(human|real person|representative|manager|supervisor|escalat\w*|complain\w*)\b")
DEFECT = re.compile(r"\b(broken|damaged|defective|faulty|stopped working|doesn'?t work|not working)\b")
POLICY_CUE = re.compile(r"\b(policy|policies|how long|how much|do you|does the shop|what happens|what are your|what is your|"
                        r"warranty|shipping|store hours|price.?match|payment methods?|gift wrap|exchange)\b")
ORDER_NUMBER = re.compile(r"\b\d{4}\b")
MY_ORDERS = re.compile(r"\b(my orders?|recent orders?|ordered|list my)\b")
ORDER_WORDS = re.compile(r"\b(order|orders|delivered|delivery|shipped|tracking|status|where is)\b")


def route_by_rules(text: str, previous=None) -> str:
    """Keyword rules, in priority order. Deliberately simple: the point is to measure what simple costs."""
    t = (text or "").lower()
    has_number = bool(ORDER_NUMBER.search(t))
    asks_for_something = bool(REFUND.search(t) or HUMAN.search(t) or DEFECT.search(t))
    if previous in ROUTES and len(t.split()) <= 6 and FOLLOW_UP.match(t) and not (asks_for_something or has_number):
        return previous                                             # a short reply to the specialist's own question, with no NEW request in it
    if asks_for_something:
        if POLICY_CUE.search(t) and not has_number:
            return "policy"                                         # "how long does a refund take?" is a question about the shop
        return "refunds"
    if has_number or MY_ORDERS.search(t):
        return "orders"
    if POLICY_CUE.search(t):
        return "policy"
    if ORDER_WORDS.search(t):
        return "orders"
    return "policy"


ROUTER_PROMPT = (
    "You route customer-support messages to ONE specialist. Answer with exactly one word: orders, policy or refunds.\n"
    "orders  - questions about the customer's own orders: where is it, status, delivery date, what they ordered, listing orders.\n"
    "policy  - how the shop works in general: shipping times and costs, warranty, refund timing, store hours, what happens if..., "
    "any question about rules, with no specific order involved.\n"
    "refunds - the customer wants money back or to return something, asks whether an order can be refunded, reports a broken or "
    "damaged item, asks for an exception, or wants to talk to a human.\n"
    "If the message is a short reply (yes, no, go ahead, thanks) to the assistant's last question, answer with the previous specialist."
)


def last_assistant_text(messages) -> str:
    """The text of the assistant's most recent reply (empty if there is none)."""
    for message in reversed(messages or []):
        if message.get("role") != "assistant":
            continue
        content = message["content"]
        if isinstance(content, str):
            return content
        return " ".join(block.get("text", "") for block in content if block.get("type") == "text").strip()
    return ""


def router_messages(text: str, previous: str, last_reply: str) -> list:
    body = (f"Previous specialist: {previous or 'none'}\n"
            f"The assistant's last reply: {(last_reply or 'none')[:300]}\n"
            f"Customer message: {text}")
    return [{"role": "user", "content": body}]


def parse_route(answer: str):
    """The first of the three words in the model's answer, or None if it said something else."""
    match = re.search(r"\b(orders|policy|refunds)\b", (answer or "").lower())
    return match.group(1) if match else None


def ask_model(text: str, previous: str, last_reply: str):
    """One model call. Returns the raw response (the caller reads the answer, the tokens and the cost)."""
    return loop.chat(router_messages(text, previous, last_reply), system=ROUTER_PROMPT)
