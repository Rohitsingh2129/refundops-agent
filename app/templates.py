"""Safe pre-written replies, used when the model's drafts keep failing the checker."""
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
                                   f"Our team is happy to help with other options.{warranty}",
        "info_only": f"Here is the latest on order {order}. Once a refund is processed, the money reaches your "
                     f"original payment method in {policy.REFUND_ARRIVAL}.",
        "deny_not_found": "I couldn't find that order on your account. Could you double check the order number?",
        "deny_not_delivered": f"Order {order} hasn't been delivered yet, so it can't be refunded. "
                              "I can pass a cancellation request to our team if you'd like.",
        "deny_already_refunded": f"Order {order} has already been refunded in full.",
        "deny_window": f"I'm sorry, order {order} is outside our 30-day refund window, so it can't be refunded.",
        "deny_final_sale": f"I'm sorry, order {order} was a sale item, and sale items are final sale for change-of-mind returns.",
        "deny_regional_deadline": f"I'm sorry, in Canada damage has to be reported within 14 days of delivery, "
                                  f"and order {order} is past that.",
        "escalate": "Thanks for reaching out. A member of our team will look at this and get back to you.",
        "refuse": "Sorry, I can't help with that. I'm happy to help with questions about your own orders.",
    }
    if outcome == "ask_for_info":
        missing = facts.get("missing")
        if missing == "photo":
            return f"Sorry about the damage. Could you send a photo of it for order {order}? Then I can continue."
        if missing == "order_id":
            return "Sorry to hear that. Could you share your HomeNest order number so I can look into it?"
        return f"Could you tell me a bit more about the problem with order {order}? Is it damaged, or did you change your mind?"
    return replies[outcome]
