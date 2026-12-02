"""
HELD-OUT ROUTING MESSAGES. Written AFTER the rules router, in ordinary customer phrasing, and each one labeled with the specialist who
SHOULD handle it BEFORE anything was measured. The rules were never adjusted to fit these (if you change the rules to fix them, they
stop being held out: write new ones). Labels follow the same definition as the exam:
  orders   the customer's own orders: where, status, what was bought, totals, listing
  policy   how the shop works in general (fees, windows, payment, shipping, hours, what is refundable)
  refunds  wanting money back or to send something back, reversing a charge, a broken or damaged item, wanting a person
"""
HOLDOUT = [
    # orders
    ("Has my package shipped yet?", "orders"), ("Can you tell me when my stuff will arrive?", "orders"),
    ("I ordered a laptop last month, what's happening with it?", "orders"), ("What did I buy on my last order?", "orders"),
    ("tracking number for 1003 please", "orders"), ("Show me everything I've bought", "orders"), ("Is order 1004 on its way?", "orders"),
    ("which orders do I have open", "orders"), ("Was my gift card order delivered?", "orders"), ("what was the total for order 1001", "orders"),
    ("My delivery is late, where is it?", "orders"), ("Can you confirm my last purchase went through?", "orders"),
    # policy
    ("What's your return policy?", "policy"), ("How many days do I have to send something back?", "policy"),
    ("Do you offer gift wrapping?", "policy"), ("Is there a fee for returning items?", "policy"), ("When do you open?", "policy"),
    ("Can I pay with PayPal?", "policy"), ("What's the warranty period for headphones?", "policy"),
    ("How long does delivery usually take?", "policy"), ("Are gift cards refundable?", "policy"),
    ("What happens when an item arrives damaged?", "policy"), ("Do you ship to Canada?", "policy"), ("Is express shipping available?", "policy"),
    # refunds
    ("I'd like to send back my headphones", "refunds"), ("This jacket is faulty, I want a replacement or my money back", "refunds"),
    ("I'd like my money returned", "refunds"), ("Cancel my order 1001 and give me my money back", "refunds"),
    ("Can you reverse the charge for 1001?", "refunds"), ("I want to speak to someone about a problem with my order", "refunds"),
    ("get me a manager", "refunds"), ("The package was damaged when it arrived", "refunds"), ("Please reimburse me for order 1005", "refunds"),
    ("I changed my mind about order 1002, can I get my money back?", "refunds"), ("I want to return order 1001", "refunds"),
    ("My item is broken", "refunds"),
]
