"""errors the fake company systems can raise"""


class OrderNotFound(Exception):
    """Same error for a missing order and someone else's order, so nobody can probe order numbers."""


class PaymentError(Exception):
    """The payment provider failed before anything was committed. Safe to retry."""


class PaymentTimeout(Exception):
    """No answer from the payment provider. The refund might or might not have gone through."""
