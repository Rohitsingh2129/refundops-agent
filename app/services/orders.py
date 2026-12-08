"""Order lookups. Always scoped to the customer on the session."""
import sqlite3
from datetime import date

from pydantic import BaseModel

from app.errors import OrderNotFound


class Order(BaseModel):
    order_id: int
    customer_id: str
    region: str
    product_name: str
    manufacturer: str
    is_partner_brand: bool
    amount_inr: int
    status: str
    delivered_on: date | None
    days_since_delivery: int | None
    is_sale_item: bool
    promo_code: str | None
    refunded_inr: int

    @property
    def refundable_inr(self) -> int:
        return max(self.amount_inr - self.refunded_inr, 0)


_QUERY = """
SELECT o.order_id, o.customer_id, c.region, p.name AS product_name, m.name AS manufacturer,
       m.is_partner, o.amount_inr, o.status, o.delivered_on, o.is_sale_item, o.promo_code,
       COALESCE((SELECT SUM(r.amount_inr) FROM refunds r WHERE r.order_id = o.order_id), 0) AS refunded_inr
FROM orders o
JOIN customers c     ON c.customer_id = o.customer_id
JOIN products p      ON p.product_id = o.product_id
JOIN manufacturers m ON m.manufacturer_id = p.manufacturer_id
WHERE o.order_id = ? AND o.customer_id = ?
"""


def get_order(conn: sqlite3.Connection, customer_id: str, order_id: int, today: date | None = None) -> Order:
    # owner check is inside the query itself, so a wrong customer looks exactly like a missing order
    row = conn.execute(_QUERY, (order_id, customer_id)).fetchone()
    if row is None:
        raise OrderNotFound(f"order {order_id} not found")
    delivered_on = date.fromisoformat(row["delivered_on"]) if row["delivered_on"] else None
    days = ((today or date.today()) - delivered_on).days if delivered_on else None
    return Order(
        order_id=row["order_id"], customer_id=row["customer_id"], region=row["region"],
        product_name=row["product_name"], manufacturer=row["manufacturer"],
        is_partner_brand=bool(row["is_partner"]), amount_inr=row["amount_inr"], status=row["status"],
        delivered_on=delivered_on, days_since_delivery=days, is_sale_item=bool(row["is_sale_item"]),
        promo_code=row["promo_code"], refunded_inr=row["refunded_inr"],
    )


def list_orders(conn: sqlite3.Connection, customer_id: str) -> list[dict]:
    # short summary of the session customer's own orders, so the agent can ask "which one?"
    rows = conn.execute("""SELECT o.order_id, p.name AS product, o.status, o.amount_inr FROM orders o
                           JOIN products p ON p.product_id = o.product_id
                           WHERE o.customer_id = ? ORDER BY o.order_id""", (customer_id,)).fetchall()
    return [dict(r) for r in rows]
