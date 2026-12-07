"""HTTP API for customers and support leads.

Who you are comes from headers the front end sets after login, never from the message body:
customers send X-Customer-Id (demo login), leads send a bearer token that maps to their lead id.
The lead id from the token is what gets written as approved_by on the refund.

    uvicorn app.api:api --reload
"""
import secrets
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from app import config, tickets
from app.service import App, open_app, reset_data

state: dict[str, App] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    # loading the embedder and graph once at boot, not on the first customer's request
    state["app"] = open_app(reset=config.RESET_ON_START)
    yield
    state.clear()


api = FastAPI(title="HomeNest refund agent", lifespan=lifespan)


class NewTicket(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    attachments: list[str] = Field(default_factory=list, max_length=5)


class Decision(BaseModel):
    decision: str = Field(pattern="^(approve|reject)$")


def get_app() -> App:
    return state["app"]


def customer(x_customer_id: str = Header()) -> str:
    return x_customer_id


def lead(authorization: str = Header(default="")) -> str:
    token = authorization.removeprefix("Bearer ").strip()
    for known, lead_id in config.LEAD_TOKENS.items():
        if token and secrets.compare_digest(token, known):
            return lead_id
    raise HTTPException(401, "lead token required")


@api.get("/health")
def health():
    return {"ok": True, "model": config.MODEL}


@api.post("/tickets")
def create_ticket(body: NewTicket, customer_id: str = Depends(customer), app: App = Depends(get_app)):
    with app.lock:
        try:
            return tickets.start_ticket(app.graph, app.conn, customer_id, body.message, body.attachments)
        except tickets.UnknownCustomer:
            raise HTTPException(404, "unknown customer")


@api.get("/tickets/{ticket_id}")
def read_ticket(ticket_id: str, customer_id: str = Depends(customer), app: App = Depends(get_app)):
    view = tickets.get_ticket(app.graph, app.conn, ticket_id)
    # someone else's ticket gets the same 404 as a missing one, so ids can't be probed
    if view is None or view["customer_id"] != customer_id:
        raise HTTPException(404, "ticket not found")
    return view


@api.get("/approvals")
def approvals(lead_id: str = Depends(lead), app: App = Depends(get_app)):
    return tickets.pending_approvals(app.graph, app.conn)


@api.post("/approvals/{ticket_id}")
def decide(ticket_id: str, body: Decision, lead_id: str = Depends(lead), app: App = Depends(get_app)):
    with app.lock:
        try:
            return tickets.decide(app.graph, app.conn, ticket_id, body.decision, approver=lead_id)
        except tickets.NotAwaitingApproval:
            raise HTTPException(409, "ticket is not waiting for approval")


@api.get("/customers")
def customers(app: App = Depends(get_app)):
    # demo login screen needs the list. a real app would have proper accounts instead
    rows = app.conn.execute("SELECT customer_id, name, region FROM customers ORDER BY customer_id").fetchall()
    orders = app.conn.execute("SELECT order_id, customer_id FROM orders ORDER BY order_id").fetchall()
    return [{**dict(r), "orders": [o["order_id"] for o in orders if o["customer_id"] == r["customer_id"]]} for r in rows]


@api.post("/demo/reset")
def reset(lead_id: str = Depends(lead), app: App = Depends(get_app)):
    with app.lock:
        reset_data(app.conn, app.saver)
    return {"ok": True}
