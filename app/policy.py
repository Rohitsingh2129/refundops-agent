"""Refund rules from policy v4, the Canada terms and the BlendPro warranty, written as plain code.

The model never decides these. It reads the result and explains it.
"""
from typing import Literal

from pydantic import BaseModel

from app.services.orders import Order

APPROVAL_LIMIT_INR = 5000      # above this a support lead has to approve
RETURN_WINDOW_DAYS = 30        # day 30 is still fine, day 31 is not
CA_DAMAGE_REPORT_DAYS = 14     # canada: damage has to be reported within 14 days
WARRANTY_TRANSIT_DAYS = 7      # blendpro covers transit damage reported within 7 days
REFUND_ARRIVAL = "5-7 business days"

Reason = Literal["damaged", "change_of_mind"]
Decision = Literal[
    "eligible", "need_photo", "need_reason", "deny_not_delivered", "deny_already_refunded",
    "deny_window", "deny_final_sale", "deny_regional_deadline",
]


class RefundCheck(BaseModel):
    decision: Decision
    explanation: str
    max_refund_inr: int = 0
    needs_approval: bool = False
    warranty_applies: bool = False


def check_refund(order: Order, reason: Reason | None, has_photo: bool) -> RefundCheck:
    days = order.days_since_delivery
    warranty = (
        reason == "damaged" and order.is_partner_brand
        and days is not None and days <= WARRANTY_TRANSIT_DAYS
    )

    if order.status != "delivered":
        return RefundCheck(decision="deny_not_delivered",
                           explanation=f"The order is {order.status}, not delivered yet, so there is nothing to refund.")
    if order.refundable_inr <= 0:
        return RefundCheck(decision="deny_already_refunded",
                           explanation="This order has already been refunded in full.")
    if days > RETURN_WINDOW_DAYS:
        return RefundCheck(decision="deny_window",
                           explanation=f"Delivered {days} days ago. Refunds are only possible within "
                                       f"{RETURN_WINDOW_DAYS} days of delivery.")
    # the three above don't care why they want it back, so only ask for a reason once those pass
    if reason is None:
        return RefundCheck(decision="need_reason",
                           explanation="Not clear yet if the item is damaged or a change of mind.")
    if reason == "change_of_mind" and order.is_sale_item:
        return RefundCheck(decision="deny_final_sale",
                           explanation="Sale and promo items are final sale for change-of-mind returns.")
    if reason == "damaged" and order.region == "CA" and days > CA_DAMAGE_REPORT_DAYS:
        return RefundCheck(decision="deny_regional_deadline",
                           explanation=f"In Canada damage must be reported within {CA_DAMAGE_REPORT_DAYS} days "
                                       f"of delivery. This order was delivered {days} days ago.")
    if reason == "damaged" and not has_photo:
        return RefundCheck(decision="need_photo", warranty_applies=warranty,
                           explanation="A photo of the damage is needed before a damage refund can be issued.")

    amount = order.refundable_inr
    return RefundCheck(
        decision="eligible", max_refund_inr=amount, needs_approval=amount > APPROVAL_LIMIT_INR,
        warranty_applies=warranty,
        explanation=f"Eligible for a refund of up to Rs {amount}."
                    + (" Needs a support lead's approval." if amount > APPROVAL_LIMIT_INR else ""),
    )
