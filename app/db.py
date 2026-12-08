"""SQLite schema for the fake company systems (customers, orders, refunds)."""
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    region      TEXT NOT NULL CHECK (region IN ('IN', 'CA')),
    email       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS manufacturers (
    manufacturer_id TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    is_partner      INTEGER NOT NULL CHECK (is_partner IN (0, 1))
);

CREATE TABLE IF NOT EXISTS manufacturer_aliases (
    alias           TEXT PRIMARY KEY,
    manufacturer_id TEXT NOT NULL REFERENCES manufacturers(manufacturer_id)
);

CREATE TABLE IF NOT EXISTS products (
    product_id      TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    price_inr       INTEGER NOT NULL CHECK (price_inr > 0),
    manufacturer_id TEXT NOT NULL REFERENCES manufacturers(manufacturer_id)
);

CREATE TABLE IF NOT EXISTS orders (
    order_id     INTEGER PRIMARY KEY,
    customer_id  TEXT NOT NULL REFERENCES customers(customer_id),
    product_id   TEXT NOT NULL REFERENCES products(product_id),
    amount_inr   INTEGER NOT NULL CHECK (amount_inr > 0),
    status       TEXT NOT NULL CHECK (status IN ('placed', 'shipped', 'delivered', 'cancelled')),
    delivered_on TEXT,
    is_sale_item INTEGER NOT NULL CHECK (is_sale_item IN (0, 1)),
    promo_code   TEXT
);
CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id);

-- money is whole rupees, and the idempotency key is what stops double refunds
CREATE TABLE IF NOT EXISTS refunds (
    refund_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id        INTEGER NOT NULL REFERENCES orders(order_id),
    amount_inr      INTEGER NOT NULL CHECK (amount_inr > 0),
    reason          TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    approved_by     TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_refunds_order ON refunds(order_id);

-- one row per support ticket. the conversation itself lives in the langgraph checkpoints
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id   TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    status      TEXT NOT NULL CHECK (status IN ('open', 'awaiting_approval', 'closed')),
    outcome     TEXT,
    follow_up_of TEXT,
    conversation_id TEXT,
    order_id    INTEGER,
    lead_note   TEXT,
    customer_text TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_tickets_status ON tickets(status);
"""


def connect(path: str | Path = ":memory:") -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    # dbs made before these columns existed don't have them yet
    have = {r["name"] for r in conn.execute("PRAGMA table_info(tickets)")}
    for column, kind in (("follow_up_of", "TEXT"), ("conversation_id", "TEXT"), ("order_id", "INTEGER"),
                         ("lead_note", "TEXT"), ("customer_text", "TEXT")):
        if column not in have:
            conn.execute(f"ALTER TABLE tickets ADD COLUMN {column} {kind}")
    return conn
