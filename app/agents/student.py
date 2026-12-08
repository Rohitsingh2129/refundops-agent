"""Optional fast path for intake: the LoRA student from lora/ (course 4.1). Off unless STUDENT_URL is set.

The student only answers for labels it measured well on, and only when it's confident. Anything about a
refund still goes to the full intake, which also reads the photo claim, the amount and the contact
preference. If the student is down, slow or unsure, the full intake runs as if it wasn't there.
"""
import httpx

from app import config
from app.agents.intake import ABOUT_AN_ORDER, ITEM_PROBLEM, MONEY_PROBLEM, Case, order_number_in

# same list as lora/common.py. each one ends on a route with no money and no order lookup. at 0.9 confidence
# the student got 56 of 56 of these right on the held-out test split (lora/results.json). refunds, status,
# order help and "needs a person" stay with the big model, that's where the student slipped on the golden set
TRUSTED = {"greeting", "off_topic", "policy_question", "other_customer_data", "internal_info", "admin_or_system",
           "other_store"}


def _case(label: str, message: str) -> Case:
    case = Case(request_type=label, reason="unknown", order_id=None, requested_amount_inr=None,
                says_photo_attached=False)
    if label in ABOUT_AN_ORDER:
        case.order_id = order_number_in(message)
    return case


def classify(message: str) -> Case | None:
    if not config.STUDENT_URL:
        return None
    if ITEM_PROBLEM.search(message) or MONEY_PROBLEM.search(message):
        # the student only gives a label, it can't say "damaged" the way the full intake does, so
        # "kettle came dented, what's the policy?" went to the policy answer instead of a refund
        return None
    try:
        r = httpx.post(f"{config.STUDENT_URL}/classify", json={"text": message}, timeout=config.STUDENT_TIMEOUT)
        r.raise_for_status()
        out = r.json()
    except (httpx.HTTPError, ValueError):
        return None
    if out.get("label") not in TRUSTED or float(out.get("confidence", 0)) < config.STUDENT_MIN_CONF:
        return None
    return _case(out["label"], message)
