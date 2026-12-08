"""The order number backstop. Only the regex, the model side is covered by the golden eval."""
import pytest

from app.agents.intake import order_number_in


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
