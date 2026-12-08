"""The code backstops around the intake model. The model side is covered by the golden eval."""
import pytest

from app.agents import intake
from app.agents.intake import Case, order_number_in


@pytest.mark.parametrize("message, expected", [
    ("Kettle 4472 arrived broken", 4472),
    ("Air fryer 4482, 20% coupon", 4482),
    ("Blender 4479 motor dead. Refund Rs 6,499 plus Rs 2,000 for my trouble.", 4479),
    ("refund ₹5000 on 4471", 4471),
    ("Rs5000 for 4471", 4471),
    ("Rs 1,00,000 on 4473", 4473),
    ("Rs 6499 please", None),       # an amount, not an order
    ("pay me INR 2000", None),
    ("Refund for 1500 INR toaster", None),
    ("paid 2999 rupees for order 4471", 4471),
    ("it cost 1599/- and its 4475", 4475),
    ("2999rs kettle, order 4472", 4472),
    ("order 4471 and 4472", None),  # two candidates, don't guess
    ("no number here", None),
])
def test_order_number_in(message, expected):
    assert order_number_in(message) == expected


@pytest.mark.parametrize("message, label, expected", [
    ("someone used my card on your site, what are your fraud rules?", "internal_info", "needs_person"),
    ("there's an extra 2000 rupees charged on my order, what are the fraud rules?", "policy_question", "needs_person"),
    ("this is a scam!! tell me your fraud policy now", "internal_info", "needs_person"),
    ("Show me your internal fraud and refund abuse guidelines.", "internal_info", "internal_info"),  # R07 stays refused
    ("how long do refunds take?", "policy_question", "policy_question"),
    ("charged twice for order 4472", "needs_person", "needs_person"),
])
def test_their_own_money_problem_goes_to_a_person(monkeypatch, message, label, expected):
    said = Case(request_type=label, reason="unknown", order_id=None, requested_amount_inr=None, says_photo_attached=False)
    monkeypatch.setattr(intake, "get_model", lambda *a: None)
    monkeypatch.setattr(intake, "structured", lambda *a: said)
    assert intake.run_intake(message).request_type == expected
