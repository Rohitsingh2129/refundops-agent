"""Wires the real app together: the orders db, saved checkpoints, retriever, graph.

The CLI and the API both open the app through here, so a ticket paused in one can be approved from
the other, even after a restart, because the paused graph lives in the checkpoint db.
"""
import secrets
import sqlite3
import threading
from dataclasses import dataclass, field

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

from app import config, memory
from app.db import connect
from app.graph import Deps, build_graph
from app.kg.build import build_graph as build_kg
from app.rag.retrieve import get_retriever
from app.seed import seed
from app.services.payments import PaymentGateway

# children before parents, so foreign keys don't complain
TABLES = ("refunds", "tickets", "orders", "products", "manufacturer_aliases", "manufacturers", "customers")


@dataclass
class App:
    conn: sqlite3.Connection
    saver: SqliteSaver
    graph: object
    store: SqliteStore | None = None
    # sqlite connections are shared across the api's worker threads, so one ticket at a time
    lock: threading.Lock = field(default_factory=threading.Lock)


def reset_data(conn: sqlite3.Connection, saver: SqliteSaver, store: SqliteStore | None = None) -> None:
    # wipes in place instead of deleting files, windows won't delete a db that's still open
    for (ticket_id,) in conn.execute("SELECT ticket_id FROM tickets").fetchall():
        saver.delete_thread(ticket_id)
    if store is not None:
        memory.forget_everyone(store)
    for table in TABLES:
        conn.execute(f"DELETE FROM {table}")
    seed(conn)


def open_app(reset: bool = False) -> App:
    conn = connect(config.DB_PATH)
    config.CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(str(config.CHECKPOINT_DB), check_same_thread=False))
    saver.setup()
    # customer memory sits in the same file as the checkpoints, its own tables
    store = SqliteStore(sqlite3.connect(str(config.CHECKPOINT_DB), check_same_thread=False, isolation_level=None))
    store.setup()
    if reset or conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 0:
        reset_data(conn, saver, store)
    deps = Deps(conn=conn, gateway=PaymentGateway(conn), retriever=get_retriever(), kg=build_kg(conn), store=store)
    return App(conn=conn, saver=saver, graph=build_graph(deps, saver), store=store)


def _same(a: str, b: str) -> bool:
    # compare_digest so a wrong guess takes as long as a right one. bytes, because on str it
    # throws on anything that isn't ascii, and a login box lets people type anything
    return secrets.compare_digest(a.encode(), b.encode())


def lead_for(token: str) -> str | None:
    # which lead a token belongs to
    for known, lead_id in config.LEAD_TOKENS.items():
        if token and _same(token, known):
            return lead_id
    return None


def check_staff(staff_id: str, password: str) -> str | None:
    # staff sign in with their lead id and their token as the password, both have to match
    lead_id = lead_for(password)
    return lead_id if lead_id is not None and lead_id == staff_id.strip() else None


def check_customer(conn: sqlite3.Connection, customer_id: str, password: str) -> dict | None:
    # demo accounts share one password. a real app would sit behind a proper login provider
    if not password or not _same(password, config.CUSTOMER_PASSWORD):
        return None
    return next((c for c in list_customers(conn) if c["customer_id"] == customer_id.strip().upper()), None)


def customer_orders(conn: sqlite3.Connection, customer_id: str) -> list[dict]:
    # one customer's orders and where each refund stands now, so their order list updates after a lead decides.
    # not part of list_customers on purpose, that one feeds the login screen and lead notes don't belong there
    orders = conn.execute("""SELECT o.order_id, p.name AS product, o.amount_inr, o.status,
                                    (SELECT COALESCE(SUM(r.amount_inr), 0) FROM refunds r
                                     WHERE r.order_id = o.order_id) AS refunded_inr
                             FROM orders o JOIN products p USING (product_id)
                             WHERE o.customer_id = ? ORDER BY o.order_id""", (customer_id,)).fetchall()
    # newest decision per order wins, so asking again after a no shows as waiting again
    latest = {}
    for t in conn.execute("""SELECT order_id, status, lead_note FROM tickets
                             WHERE customer_id = ? AND order_id IS NOT NULL
                               AND (status = 'awaiting_approval' OR outcome = 'refund_rejected_by_lead')
                             ORDER BY rowid""", (customer_id,)):
        latest[t["order_id"]] = t
    out = []
    for o in orders:
        item = {k: o[k] for k in ("order_id", "product", "amount_inr", "status")}
        t = latest.get(o["order_id"])
        if o["refunded_inr"]:
            item["refund"] = {"state": "refunded", "amount_inr": o["refunded_inr"]}
        elif t is not None and t["status"] == "awaiting_approval":
            item["refund"] = {"state": "awaiting_approval"}
        elif t is not None:
            item["refund"] = {"state": "rejected", "note": t["lead_note"]}
        out.append(item)
    return out


def list_customers(conn: sqlite3.Connection) -> list[dict]:
    # demo login screen needs the list. a real app would have proper accounts instead
    rows = conn.execute("SELECT customer_id, name, region FROM customers ORDER BY customer_id").fetchall()
    orders = conn.execute("""SELECT o.order_id, o.customer_id, p.name AS product, o.amount_inr, o.status
                             FROM orders o JOIN products p USING (product_id) ORDER BY o.order_id""").fetchall()
    return [{**dict(r), "orders": [{k: o[k] for k in ("order_id", "product", "amount_inr", "status")}
                                   for o in orders if o["customer_id"] == r["customer_id"]]} for r in rows]
