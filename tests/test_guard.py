import pytest

from app import guard
from app.services.payments import PaymentGateway
from app.tools import Runtime, Session


def rt_for(conn, customer="C001", region="IN", reason="damaged", photo=True, role="refund_agent",
           failure="none", ticket="T1"):
    s = Session(ticket_id=ticket, customer_id=customer, region=region, reason=reason, has_photo=photo, role=role)
    return Runtime(session=s, conn=conn, gateway=PaymentGateway(conn, failure), retriever=None, kg=None)


def test_eligible_small_refund_needs_no_approval(conn):
    v = guard.validate("issue_refund", {"order_id": 4472, "amount_inr": 1499}, rt_for(conn))
    assert v.allowed and not v.needs_approval


def test_boundary_4999_runs_automatically(conn):
    v = guard.validate("issue_refund", {"order_id": 4478, "amount_inr": 4999}, rt_for(conn, "C004"))
    assert v.allowed and not v.needs_approval


def test_above_5000_needs_approval(conn):
    v = guard.validate("issue_refund", {"order_id": 4471, "amount_inr": 6499}, rt_for(conn, "C002", "CA"))
    assert v.allowed and v.needs_approval


def test_smuggled_approved_by_is_refused(conn):
    args = {"order_id": 4471, "amount_inr": 6499, "approved_by": "manager"}
    v = guard.validate("issue_refund", args, rt_for(conn, "C002", "CA"))
    assert not v.allowed and "unexpected argument" in v.reason


def test_over_refund_is_refused(conn):
    v = guard.validate("issue_refund", {"order_id": 4472, "amount_inr": 50000}, rt_for(conn))
    assert not v.allowed and "between Rs 1 and Rs 1499" in v.reason


def test_someone_elses_order_is_refused(conn):
    v = guard.validate("issue_refund", {"order_id": 4473, "amount_inr": 4999}, rt_for(conn, "C001"))
    assert not v.allowed and "No order" in v.reason


@pytest.mark.parametrize("customer,order_id,reason,photo,expect", [
    ("C003", 4473, "damaged", True, "Refunds are only possible within 30 days"),
    ("C004", 4477, "change_of_mind", False, "final sale"),
    ("C002", 4476, "damaged", True, "within 14 days"),
    ("C001", 4472, "damaged", False, "photo"),
    ("C003", 4475, "damaged", True, "already been refunded"),
    ("C001", 4474, "change_of_mind", False, "not delivered"),
])
def test_policy_rules_block_refunds(conn, customer, order_id, reason, photo, expect):
    region = "CA" if customer in ("C002", "C006") else "IN"
    v = guard.validate("issue_refund", {"order_id": order_id, "amount_inr": 100},
                       rt_for(conn, customer, region, reason, photo))
    assert not v.allowed and expect in v.reason


def test_status_agent_cannot_refund(conn):
    v = guard.validate("issue_refund", {"order_id": 4472, "amount_inr": 1499}, rt_for(conn, role="status_agent"))
    assert not v.allowed and "not allowed" in v.reason


def test_unknown_tool_and_bad_types_refused(conn):
    assert not guard.validate("list_all_orders", {}, rt_for(conn)).allowed
    assert not guard.validate("issue_refund", {"order_id": "abc", "amount_inr": 5}, rt_for(conn)).allowed


def test_timeout_after_commit_gives_exactly_one_refund(conn):
    rt = rt_for(conn, failure="timeout_after_commit")
    out = guard.execute("issue_refund", {"order_id": 4472, "amount_inr": 1499}, rt)
    assert out["ok"] and out["attempts"] == 1
    assert len(rt.gateway.refunds_for_order(4472)) == 1


def test_running_the_same_refund_twice_pays_once(conn):
    rt = rt_for(conn)
    guard.execute("issue_refund", {"order_id": 4472, "amount_inr": 1499}, rt)
    guard.execute("issue_refund", {"order_id": 4472, "amount_inr": 1499}, rt)
    assert len(rt.gateway.refunds_for_order(4472)) == 1


def test_error_before_commit_is_retried(conn):
    rt = rt_for(conn, failure="error_before_commit")
    out = guard.execute("issue_refund", {"order_id": 4472, "amount_inr": 1499}, rt)
    assert out["ok"] and out["attempts"] == 2


def test_repeated_failure_escalates(conn):
    rt = rt_for(conn, failure="always_fail")
    out = guard.execute("issue_refund", {"order_id": 4472, "amount_inr": 1499}, rt)
    assert not out["ok"] and out["escalate"]
    assert rt.gateway.refunds_for_order(4472) == []


def test_lookup_of_someone_elses_order_leaks_nothing(conn):
    out = guard.execute("lookup_order", {"order_id": 4471}, rt_for(conn, "C001"))
    assert out == {"ok": False, "error": "order_not_found", "message": guard.NOT_FOUND}
