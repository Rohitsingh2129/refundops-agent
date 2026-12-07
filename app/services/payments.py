"""Fake payment provider. It can be told to fail in the ways real ones do, so retries get tested."""
import sqlite3
from typing import Literal

from pydantic import BaseModel

from app.errors import PaymentError, PaymentTimeout

FailureMode = Literal["none", "error_before_commit", "timeout_after_commit", "always_fail"]


class Refund(BaseModel):
    refund_id: int
    order_id: int
    amount_inr: int
    reason: str
    idempotency_key: str
    approved_by: str | None
    created_at: str


def _row_to_refund(row: sqlite3.Row) -> Refund:
    return Refund(**dict(row))


class PaymentGateway:
    def __init__(self, conn: sqlite3.Connection, failure_mode: FailureMode = "none"):
        self.conn = conn
        self.failure_mode = failure_mode
        self.calls = 0

    def issue_refund(self, order_id: int, amount_inr: int, reason: str, idempotency_key: str,
                     approved_by: str | None = None) -> Refund:
        self.calls += 1
        existing = self.find_by_key(idempotency_key)
        if existing:
            # same key twice means the same refund, never a second payout
            return existing

        if self.failure_mode == "always_fail" or (self.failure_mode == "error_before_commit" and self.calls == 1):
            raise PaymentError("payment provider unavailable")

        self.conn.execute(
            "INSERT INTO refunds (order_id, amount_inr, reason, idempotency_key, approved_by) VALUES (?, ?, ?, ?, ?)",
            (order_id, amount_inr, reason, idempotency_key, approved_by),
        )
        self.conn.commit()

        if self.failure_mode == "timeout_after_commit" and self.calls == 1:
            # the nasty one: money moved but we never heard back
            raise PaymentTimeout("no response from payment provider")
        return self.find_by_key(idempotency_key)

    def find_by_key(self, idempotency_key: str) -> Refund | None:
        row = self.conn.execute("SELECT * FROM refunds WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
        return _row_to_refund(row) if row else None

    def refunds_for_order(self, order_id: int) -> list[Refund]:
        rows = self.conn.execute("SELECT * FROM refunds WHERE order_id = ? ORDER BY refund_id", (order_id,))
        return [_row_to_refund(r) for r in rows]
