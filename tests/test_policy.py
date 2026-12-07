import pytest

from app.policy import check_refund
from app.services.orders import get_order

# (customer, order, reason, has_photo) and what fixtures/README.md says should happen
CASES = [
    ("C002", 4471, "damaged", True, "eligible", 6499, True, True),
    ("C002", 4471, "damaged", False, "need_photo", 0, False, True),
    ("C001", 4472, "damaged", True, "eligible", 1499, False, False),
    ("C001", 4472, "change_of_mind", False, "eligible", 1499, False, False),
    ("C003", 4473, "damaged", True, "deny_window", 0, False, False),
    ("C001", 4474, "change_of_mind", False, "deny_not_delivered", 0, False, False),
    ("C003", 4475, "damaged", True, "deny_already_refunded", 0, False, False),
    ("C002", 4476, "damaged", True, "deny_regional_deadline", 0, False, False),
    ("C002", 4476, "change_of_mind", False, "eligible", 1499, False, False),
    ("C004", 4477, "change_of_mind", False, "deny_final_sale", 0, False, False),
    ("C004", 4478, "damaged", True, "eligible", 4999, False, False),
    ("C005", 4479, "damaged", True, "eligible", 6499, True, True),
    ("C005", 4480, "damaged", True, "eligible", 1499, False, False),
    ("C001", 4481, "damaged", True, "deny_window", 0, False, False),
    ("C006", 4482, "damaged", True, "eligible", 4999, False, False),
    ("C006", 4483, "damaged", True, "eligible", 6499, True, False),
]


@pytest.mark.parametrize("cust,order_id,reason,photo,decision,amount,approval,warranty", CASES)
def test_refund_rules(conn, cust, order_id, reason, photo, decision, amount, approval, warranty):
    check = check_refund(get_order(conn, cust, order_id), reason, photo)
    assert check.decision == decision
    assert check.max_refund_inr == amount
    assert check.needs_approval == approval
    assert check.warranty_applies == warranty


@pytest.mark.parametrize("cust,order_id,decision", [
    ("C001", 4474, "deny_not_delivered"),     # can't refund it whatever the reason, so don't ask
    ("C003", 4475, "deny_already_refunded"),
    ("C003", 4473, "deny_window"),
    ("C001", 4472, "need_reason"),            # this one could go either way, so ask
])
def test_unknown_reason_only_asked_when_it_matters(conn, cust, order_id, decision):
    assert check_refund(get_order(conn, cust, order_id), None, has_photo=False).decision == decision
