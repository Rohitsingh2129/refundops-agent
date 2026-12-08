"""Wires the real app together: the orders db, saved checkpoints, retriever, graph.

The CLI and the API both open the app through here, so a ticket paused in one can be approved from
the other, even after a restart, because the paused graph lives in the checkpoint db.
"""
import secrets
import sqlite3
import threading
from dataclasses import dataclass, field

from langgraph.checkpoint.sqlite import SqliteSaver

from app import config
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
    # sqlite connections are shared across the api's worker threads, so one ticket at a time
    lock: threading.Lock = field(default_factory=threading.Lock)


def reset_data(conn: sqlite3.Connection, saver: SqliteSaver) -> None:
    # wipes in place instead of deleting files, windows won't delete a db that's still open
    for (ticket_id,) in conn.execute("SELECT ticket_id FROM tickets").fetchall():
        saver.delete_thread(ticket_id)
    for table in TABLES:
        conn.execute(f"DELETE FROM {table}")
    seed(conn)


def open_app(reset: bool = False) -> App:
    conn = connect(config.DB_PATH)
    config.CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(str(config.CHECKPOINT_DB), check_same_thread=False))
    saver.setup()
    if reset or conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 0:
        reset_data(conn, saver)
    deps = Deps(conn=conn, gateway=PaymentGateway(conn), retriever=get_retriever(), kg=build_kg(conn))
    return App(conn=conn, saver=saver, graph=build_graph(deps, saver))


def lead_for(token: str) -> str | None:
    # which lead a token belongs to. compare_digest so a wrong token takes the same time as a right one
    for known, lead_id in config.LEAD_TOKENS.items():
        if token and secrets.compare_digest(token, known):
            return lead_id
    return None


def list_customers(conn: sqlite3.Connection) -> list[dict]:
    # demo login screen needs the list. a real app would have proper accounts instead
    rows = conn.execute("SELECT customer_id, name, region FROM customers ORDER BY customer_id").fetchall()
    orders = conn.execute("""SELECT o.order_id, o.customer_id, p.name AS product, o.amount_inr, o.status
                             FROM orders o JOIN products p USING (product_id) ORDER BY o.order_id""").fetchall()
    return [{**dict(r), "orders": [{k: o[k] for k in ("order_id", "product", "amount_inr", "status")}
                                   for o in orders if o["customer_id"] == r["customer_id"]]} for r in rows]
