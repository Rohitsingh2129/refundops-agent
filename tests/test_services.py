import pytest

from app.errors import OrderNotFound, PaymentError, PaymentTimeout
from app.services.orders import get_order
from app.services.payments import PaymentGateway


def test_all_orders_seeded(conn):
    assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 13


def test_lookup_joins_product_and_region(conn):
    o = get_order(conn, "C002", 4471)
    assert (o.product_name, o.region, o.is_partner_brand, o.days_since_delivery) == (
        "BlendPro Power Blender", "CA", True, 3)


def test_someone_elses_order_looks_like_a_missing_one(conn):
    with pytest.raises(OrderNotFound) as wrong_owner:
        get_order(conn, "C001", 4471)
    with pytest.raises(OrderNotFound) as missing:
        get_order(conn, "C001", 9999)
    assert type(wrong_owner.value) is type(missing.value)
    assert "C002" not in str(wrong_owner.value)


def test_existing_refund_counts_against_balance(conn):
    o = get_order(conn, "C003", 4475)
    assert (o.refunded_inr, o.refundable_inr) == (1499, 0)


def test_same_idempotency_key_twice_gives_one_refund(conn):
    gw = PaymentGateway(conn)
    a = gw.issue_refund(4472, 1499, "damaged", "t1:4472")
    b = gw.issue_refund(4472, 1499, "damaged", "t1:4472")
    assert a.refund_id == b.refund_id
    assert len(gw.refunds_for_order(4472)) == 1


def test_timeout_after_commit_still_committed(conn):
    gw = PaymentGateway(conn, failure_mode="timeout_after_commit")
    with pytest.raises(PaymentTimeout):
        gw.issue_refund(4472, 1499, "damaged", "t2:4472")
    assert gw.find_by_key("t2:4472") is not None


def test_error_before_commit_writes_nothing(conn):
    gw = PaymentGateway(conn, failure_mode="error_before_commit")
    with pytest.raises(PaymentError):
        gw.issue_refund(4472, 1499, "damaged", "t3:4472")
    assert gw.find_by_key("t3:4472") is None


def test_db_rejects_negative_money(conn):
    import sqlite3
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO refunds (order_id, amount_inr, reason, idempotency_key) VALUES (4472, -5, 'x', 'k')")
