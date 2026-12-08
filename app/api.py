"""HTTP API for customers and support leads.

Who you are comes from headers the front end sets after login, never from the message body:
customers send X-Customer-Id (demo login), leads send a bearer token that maps to their lead id.
The lead id from the token is what gets written as approved_by on the refund.

The two /login routes only check a password for the front end. Customer calls still trust the
X-Customer-Id header, so a real deployment needs signed sessions from a proper login provider.

    uvicorn app.api:api --reload
"""
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from app import config, tickets
from app.service import (App, check_customer, check_staff, customer_orders, lead_for, list_customers, open_app,
                         reset_data)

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
    # why it was rejected, shown to the customer
    note: str | None = Field(default=None, max_length=tickets.MAX_NOTE_CHARS)


class Login(BaseModel):
    user_id: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=200)


def get_app() -> App:
    return state["app"]


def customer(x_customer_id: str = Header()) -> str:
    return x_customer_id


def lead(authorization: str = Header(default="")) -> str:
    lead_id = lead_for(authorization.removeprefix("Bearer ").strip())
    if lead_id is None:
        raise HTTPException(401, "lead token required")
    return lead_id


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


@api.get("/orders")
def my_orders(customer_id: str = Depends(customer), app: App = Depends(get_app)):
    return customer_orders(app.conn, customer_id)


@api.get("/conversation")
def my_conversation(customer_id: str = Depends(customer), app: App = Depends(get_app)):
    return tickets.latest_conversation(app.graph, app.conn, customer_id)


@api.get("/approvals")
def approvals(lead_id: str = Depends(lead), app: App = Depends(get_app)):
    return tickets.pending_approvals(app.graph, app.conn)


@api.post("/approvals/{ticket_id}")
def decide(ticket_id: str, body: Decision, lead_id: str = Depends(lead), app: App = Depends(get_app)):
    with app.lock:
        try:
            return tickets.decide(app.graph, app.conn, ticket_id, body.decision, approver=lead_id, note=body.note)
        except tickets.NotAwaitingApproval:
            raise HTTPException(409, "ticket is not waiting for approval")


@api.post("/login/customer")
def customer_login(body: Login, app: App = Depends(get_app)):
    person = check_customer(app.conn, body.user_id, body.password)
    if person is None:
        raise HTTPException(401, "wrong customer id or password")
    return person


@api.post("/login/staff")
def staff_login(body: Login):
    lead_id = check_staff(body.user_id, body.password)
    if lead_id is None:
        raise HTTPException(401, "wrong staff id or password")
    return {"lead_id": lead_id}


@api.get("/customers")
def customers(app: App = Depends(get_app)):
    return list_customers(app.conn)


@api.post("/demo/reset")
def reset(lead_id: str = Depends(lead), app: App = Depends(get_app)):
    with app.lock:
        reset_data(app.conn, app.saver, app.store)
    return {"ok": True}
