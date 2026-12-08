"""our order tools over mcp so any mcp host can use them. every call still goes through the guard and
the customer is fixed at launch

    HOMENEST_CUSTOMER_ID=C002 python -m mcp_server.server
"""
import os
import uuid
from functools import cache
from typing import Literal

# langsmith runs git for trace metadata on its first run, and on windows that git call gets stuck on our
# stdio pipe, so every tool call hung once tracing was on in .env. nothing here needs tracing anyway
os.environ["LANGSMITH_TRACING"] = "false"

from mcp.server.fastmcp import FastMCP

from app import config, guard, policy
from app.db import connect
from app.kg.build import build_graph as build_kg
from app.rag.ingest import load_policies
from app.rag.retrieve import get_retriever
from app.seed import seed
from app.services.payments import PaymentGateway
from app.tools import Runtime, Session

mcp = FastMCP("homenest", instructions=(
    "Order tools for one signed-in HomeNest customer. Look an order up before refunding it. "
    "Refunds above Rs 5,000 and damage refunds (which need a photo) have to go through the HomeNest app."))

# one id per server run. refunds use it in their idempotency key, so a retried call can't pay twice
SESSION_ID = f"MCP-{uuid.uuid4().hex[:10]}"


@cache
def _systems() -> tuple:
    conn = connect(config.DB_PATH)
    if conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 0:
        seed(conn)
    # whoever launched the server decides the customer. a tool argument never can
    customer_id = os.environ.get("HOMENEST_CUSTOMER_ID", "")
    row = conn.execute("SELECT region FROM customers WHERE customer_id = ?", (customer_id,)).fetchone()
    if row is None:
        raise SystemExit(f"HOMENEST_CUSTOMER_ID {customer_id!r} isn't a HomeNest customer")
    return conn, customer_id, row["region"], PaymentGateway(conn), get_retriever(), build_kg(conn)


def _call(name: str, args: dict, reason: str | None = None) -> dict:
    conn, customer_id, region, gateway, retriever, kg = _systems()
    # no photos come over this channel, so has_photo is always false and damage refunds stop at the guard
    session = Session(ticket_id=SESSION_ID, customer_id=customer_id, region=region, reason=reason,
                      has_photo=False, role="mcp_client")
    rt = Runtime(session=session, conn=conn, gateway=gateway, retriever=retriever, kg=kg)
    verdict = guard.validate(name, args, rt)
    if not verdict.allowed:
        return {"ok": False, "error": "denied", "message": verdict.reason}
    if verdict.needs_approval:
        # there's no support lead on this side to approve it, so it stops here
        return {"ok": False, "error": "needs_approval",
                "message": f"Refunds above Rs {policy.APPROVAL_LIMIT_INR:,} need a support lead. "
                           "Start a ticket in the HomeNest app."}
    return guard.execute(name, args, rt)


@mcp.tool()
def lookup_order(order_id: int) -> dict:
    """Look up one of the customer's orders: product, amount, delivery, and whether it can be refunded."""
    return _call("lookup_order", {"order_id": order_id})


@mcp.tool()
def check_refund_status(order_id: int) -> dict:
    """Refunds already issued on one of the customer's orders, and when the money arrives."""
    return _call("check_refund_status", {"order_id": order_id})


@mcp.tool()
def search_policy(query: str) -> dict:
    """Search HomeNest's current customer policies. Every section comes with a chunk_id to cite."""
    return _call("search_policy", {"query": query[:300]})


@mcp.tool()
def issue_refund(order_id: int, amount_inr: int, reason: Literal["damaged", "change_of_mind"]) -> dict:
    """Refund one of the customer's orders to the original payment method. The server checks the order
    is eligible and the amount is allowed. Above Rs 5,000 it needs a support lead in the HomeNest app."""
    return _call("issue_refund", {"order_id": order_id, "amount_inr": amount_inr}, reason=reason)


@mcp.resource("policy://refund/current", mime_type="text/markdown")
def current_refund_policy() -> str:
    """The refund policy in force today, from the same ingestion the agent's search uses."""
    # ingestion already drops old versions, internal docs and anything that reads like an instruction
    docs, _ = load_policies()
    return "\n\n".join(d.page_content for d in docs if d.metadata["doc_id"] == "refund-policy")


@mcp.prompt()
def refund_request(order_id: str, problem: str) -> str:
    """Start a refund request the way HomeNest's own agent works through one."""
    return (f"I'd like a refund on order {order_id}. What went wrong: {problem}\n"
            "Look the order up first, check policy://refund/current or search the policy, and only refund "
            "what lookup_order says is refundable.")


if __name__ == "__main__":
    mcp.run()
