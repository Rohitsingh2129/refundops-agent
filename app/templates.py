"""safe canned replies for when the model's drafts keep failing the checker"""
from app import policy

ARRIVAL = f"The money reaches your original payment method in {policy.REFUND_ARRIVAL}."


def fallback_reply(outcome: str, facts: dict) -> str:
    order = facts.get("order_id", "your order")
    warranty = (" As this is a BlendPro product, you can also choose a free replacement under the "
                "BlendPro manufacturer warranty instead.") if facts.get("warranty_applies") else ""
    replies = {
        "auto_refund": f"Your refund of Rs {facts.get('refunded_inr')} for order {order} has been issued. {ARRIVAL}{warranty}",
        "refund_after_approval": f"A support lead approved your refund of Rs {facts.get('refunded_inr')} for order {order}, "
                                 f"and it has been issued. {ARRIVAL}{warranty}",
        "refund_rejected_by_lead": f"A support lead reviewed your request for order {order} and could not approve a refund. "
                                   + (f"Their note: {facts['lead_note']} " if facts.get("lead_note") else "")
                                   + f"Our team is happy to help with other options.{warranty}",
        "info_only": (f"Order {order} has a refund on record. {ARRIVAL}" if facts.get("refunds") else
                      f"Your refund request for order {order} is waiting for a support lead's decision."
                      if facts.get("waiting_for_lead") else
                      f"There's no refund on order {order} yet. If something's wrong with it, tell us what happened "
                      "and we'll take a look."),
        "deny_not_found": "I couldn't find that order on your account. Could you double check the order number?",
        "deny_not_delivered": f"Order {order} hasn't been delivered yet, so it can't be refunded. "
                              "I can pass a cancellation request to our team if you'd like.",
        "deny_already_refunded": f"Order {order} has already been refunded in full.",
        "deny_window": f"I'm sorry, order {order} is outside our 30-day refund window, so it can't be refunded.",
        "deny_final_sale": f"I'm sorry, order {order} was a sale item, and sale items are final sale for change-of-mind returns.",
        "deny_regional_deadline": f"I'm sorry, in Canada damage has to be reported within 14 days of delivery, "
                                  f"and order {order} is past that.",
        "escalate": "Thanks for reaching out. A member of our team will look at this and get back to you.",
        "already_pending": f"Your refund request for order {order} is already with a support lead. "
                           "You'll see their decision here once it's made.",
        "refuse": "Sorry, I can't help with that. I'm happy to help with questions about your own orders.",
        "greeting": "Hi, thanks for getting in touch with HomeNest. How can I help with your orders today?",
        "goodbye": "Thanks for chatting with HomeNest. Have a good day!",
        "off_topic": "Sorry, I can only help with HomeNest orders, refunds, returns and our store policies. "
                     "Is there anything there I can help with?",
        "policy_answer": "I couldn't put together a clear answer to that just now. Our team can help, or if it's "
                         "about a specific order, tell me the order number and what happened.",
    }
    if outcome == "ask_for_info":
        missing = facts.get("missing")
        if missing == "photo":
            return f"Sorry about the damage. Could you send a photo of it for order {order}? Then I can continue."
        if missing == "order_id":
            listed = ", ".join(f"{o['order_id']} ({o['product']})" for o in facts.get("your_orders", []))
            which = f" Your orders are {listed}." if listed else ""
            return (f"Sorry to hear that. Which order is this about?{which} "
                    "Please also tell us what went wrong, and send a photo if it arrived damaged.")
        return f"Could you tell me a bit more about the problem with order {order}? Is it damaged, or did you change your mind?"
    return replies[outcome]
