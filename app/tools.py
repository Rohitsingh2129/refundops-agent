"""The tools the refund agent can ask for.

The model only sees the visible arguments. Everything sensitive (who the customer is, the db,
idempotency keys, who approved) rides in the hidden `rt` argument that our code fills in.
"""
import sqlite3
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import networkx as nx
from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel

from app import policy, skills
from app.kg.build import related_policies
from app.rag.retrieve import PolicyRetriever
from app.services.orders import get_order
from app.services.payments import PaymentGateway


class Session(BaseModel):
    """What we actually know about this ticket. Comes from login and intake, never from the model."""
    ticket_id: str
    customer_id: str
    region: str
    reason: policy.Reason | None = None
    has_photo: bool = False
    role: Literal["refund_agent", "status_agent", "mcp_client"] = "refund_agent"


@dataclass
class Runtime:
    session: Session
    conn: sqlite3.Connection
    gateway: PaymentGateway
    retriever: PolicyRetriever
    kg: nx.DiGraph
    approved_by: str | None = None


Rt = Annotated[Any, InjectedToolArg]


@tool
def lookup_order(order_id: int, rt: Rt) -> dict:
    """Look up one of this customer's orders by its order number. Returns the product, amount,
    delivery status, sale info, and a refund_check saying whether a refund is allowed under policy,
    why, and the maximum amount. Always call this before anything else about an order."""
    order = get_order(rt.conn, rt.session.customer_id, order_id)
    check = policy.check_refund(order, rt.session.reason, rt.session.has_photo)
    return {
        "order_id": order.order_id, "product": order.product_name, "brand": order.manufacturer,
        "partner_brand": order.is_partner_brand, "amount_inr": order.amount_inr, "status": order.status,
        "days_since_delivery": order.days_since_delivery, "bought_on_sale": order.is_sale_item,
        "already_refunded_inr": order.refunded_inr, "region": order.region,
        "refund_check": check.model_dump(),
    }


@tool
def get_related_policies(order_id: int, rt: Rt) -> list[dict]:
    """List the policy documents that apply to this order (general refund policy, regional terms,
    manufacturer warranty), found by walking from the order to its product, brand and region."""
    get_order(rt.conn, rt.session.customer_id, order_id)
    return related_policies(rt.kg, order_id)


# doc_ids used to be list[str] | None. the ollama client drops "anyOf" from tool schemas, so the
# model's calls with doc_ids got silently thrown away. a plain list with an empty default fixes it
@tool
def search_policy(query: str, rt: Rt, doc_ids: list[str] = []) -> list[dict]:  # noqa: B006, never mutated
    """Search HomeNest's current customer policies. Pass doc_ids from get_related_policies to search
    only those documents. Returns policy sections with a chunk_id you must cite."""
    hits = rt.retriever.search(query, region=rt.session.region, doc_ids=doc_ids, k=4)
    return [{"chunk_id": d.id, "doc_id": d.metadata["doc_id"], "version": d.metadata["version"],
             "section": d.metadata["heading"], "text": d.page_content} for d in hits]


@tool
def issue_refund(order_id: int, amount_inr: int, rt: Rt) -> dict:
    """Issue a refund to the customer's original payment method. Only call this when lookup_order's
    refund_check says eligible, and never for more than max_refund_inr. Refunds above Rs 5,000 are
    paused automatically until a support lead approves."""
    # the guard runs this, with retries and the idempotency key, see guard.execute_refund
    raise RuntimeError("issue_refund must go through the guard")


@tool
def check_refund_status(order_id: int, rt: Rt) -> dict:
    """Check refunds already issued for one of this customer's orders and when the money arrives."""
    get_order(rt.conn, rt.session.customer_id, order_id)
    refunds = rt.gateway.refunds_for_order(order_id)
    return {
        "order_id": order_id,
        "refunds": [{"amount_inr": r.amount_inr, "issued_on": r.created_at[:10], "status": "processed"} for r in refunds],
        "money_arrives": f"{policy.REFUND_ARRIVAL} after the refund is processed, to the original payment method",
    }


@tool
def load_skill(name: str, rt: Rt) -> str:
    """Load the step by step procedure for one of the skills listed under SKILLS. Call it first when a
    skill fits the ticket, then follow it."""
    # every tool gets the runtime, this one just doesn't need it
    body = skills.load(name)
    return body if body else f"No skill called {name}. Available: {', '.join(skills.names())}"


TOOLS = {t.name: t for t in (lookup_order, get_related_policies, search_policy, issue_refund, check_refund_status,
                             load_skill)}
