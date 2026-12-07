"""Loads fixtures/seed_data.json into the database. Run: python -m app.seed"""
import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from app import config
from app.db import connect


def seed(conn: sqlite3.Connection, today: date | None = None, fixtures: Path = config.FIXTURES) -> None:
    data = json.loads(Path(fixtures).read_text(encoding="utf-8"))
    today = today or date.today()

    conn.executemany("INSERT INTO customers VALUES (:customer_id, :name, :region, :email)", data["customers"])
    conn.executemany(
        "INSERT INTO manufacturers VALUES (:manufacturer_id, :name, :is_partner)", data["manufacturers"]
    )
    conn.executemany(
        "INSERT INTO manufacturer_aliases VALUES (?, ?)", list(data["manufacturer_aliases"].items())
    )
    conn.executemany(
        "INSERT INTO products VALUES (:product_id, :name, :price_inr, :manufacturer_id)", data["products"]
    )
    for o in data["orders"]:
        # fixtures say "delivered N days ago", so turn that into a real date relative to today
        days = o["delivered_days_ago"]
        delivered_on = (today - timedelta(days=days)).isoformat() if days is not None else None
        conn.execute(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (o["order_id"], o["customer_id"], o["product_id"], o["amount_inr"], o["status"],
             delivered_on, int(o["is_sale_item"]), o["promo_code"]),
        )
    conn.executemany(
        "INSERT INTO refunds (order_id, amount_inr, reason, idempotency_key, approved_by) "
        "VALUES (:order_id, :amount_inr, :reason, :idempotency_key, :approved_by)",
        data["refunds"],
    )
    conn.commit()


def fresh_db(path: str | Path = ":memory:", today: date | None = None) -> sqlite3.Connection:
    if str(path) != ":memory:" and Path(path).exists():
        Path(path).unlink()
    conn = connect(path)
    seed(conn, today=today)
    return conn


if __name__ == "__main__":
    conn = fresh_db(config.DB_PATH)
    n = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    print(f"seeded {n} orders into {config.DB_PATH}")
