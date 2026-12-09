"""ticket lifecycle on top of the graph: start, resume after a lead decides, read status"""
import json
import uuid
from pathlib import Path

from langgraph.types import Command

from app import config
from app.input_guard import mask_pii, prepare
from app.observability import run_config
from app.trace import explain

MAX_NOTE_CHARS = 500
# how much of a conversation comes back when someone signs in again
MAX_RESTORED = 20
TRACE_FIELDS = ("ticket_id", "customer_id", "region", "message", "pii_masked", "flags", "case", "tool_log",
                "outcome", "facts", "citations", "reply", "check", "reply_source", "needs_human")


class UnknownCustomer(Exception):
    pass


class NotAwaitingApproval(Exception):
    pass


def new_ticket_id() -> str:
    return f"T-{uuid.uuid4().hex[:10]}"


def _config(ticket_id: str) -> dict:
    return {"configurable": {"thread_id": ticket_id}, "recursion_limit": 40}


def start_ticket(graph, conn, customer_id: str, message: str, attachments: list[str] | None = None,
                 ticket_id: str | None = None, trace_dir: Path | None = config.TRACE_DIR) -> dict:
    row = conn.execute("SELECT region FROM customers WHERE customer_id = ?", (customer_id,)).fetchone()
    if row is None:
        raise UnknownCustomer(customer_id)
    ticket_id = ticket_id or new_ticket_id()
    files = list(attachments or [])
    # just this message, masked like everything else. a follow up's state holds the joined text,
    # this is what the chat shows when it comes back after a sign in
    own_text = mask_pii(message)[0]
    latest = _latest_recent(conn, customer_id)
    # every message is its own ticket, so each decision and approval stays separate. messages close
    # together share one conversation reference though, that's the number the customer sees
    conversation = (latest["conversation_id"] or latest["ticket_id"]) if latest else ticket_id
    earlier = _open_question(graph, latest)
    if earlier:
        # the agent just asked this customer for something, so this message is the answer.
        # read it together with the original request, photos included
        before = graph.get_state(_config(earlier)).values
        message = before["message"] + "\n" + message
        files = [*before.get("attachments", []), *files]
    # pii is masked here, before the graph, so raw phone numbers never land in state, checkpoints or traces
    state = {"ticket_id": ticket_id, "customer_id": customer_id, "region": row["region"],
             "attachments": files, **prepare(message), "answering": bool(earlier),
             "previous": {} if earlier else _previous(graph, conn, latest)}
    conn.execute("INSERT INTO tickets (ticket_id, customer_id, status, follow_up_of, conversation_id, customer_text) "
                 "VALUES (?, ?, 'open', ?, ?, ?)", (ticket_id, customer_id, earlier, conversation, own_text))
    conn.commit()
    graph.invoke(state, run_config(ticket_id, customer_id, conversation))
    return _sync(graph, conn, ticket_id, trace_dir)


def decide(graph, conn, ticket_id: str, decision: str, approver: str, note: str | None = None,
           trace_dir: Path | None = config.TRACE_DIR) -> dict:
    if decision not in ("approve", "reject"):
        raise ValueError("decision must be approve or reject")
    # the lead's reason for saying no. the customer sees it, so it's kept short
    note = (note or "").strip()[:MAX_NOTE_CHARS] or None
    # two leads clicking approve at once, or approving a closed ticket, should be a clear no
    if _pending_interrupt(graph, ticket_id) is None:
        raise NotAwaitingApproval(ticket_id)
    # approver comes from whoever is logged in as a lead, never from anything the model or customer wrote
    row = conn.execute("SELECT customer_id, conversation_id FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
    graph.invoke(Command(resume={"decision": decision, "approver": approver, "note": note}),
                 run_config(ticket_id, row and row["customer_id"], row and row["conversation_id"]))
    return _sync(graph, conn, ticket_id, trace_dir)


def get_ticket(graph, conn, ticket_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
    if row is None:
        return None
    return _view(graph, ticket_id, dict(row))


def latest_conversation(graph, conn, customer_id: str) -> list[dict]:
    """The customer's most recent conversation, oldest message first, with every ticket as it stands now."""
    row = conn.execute("SELECT ticket_id, conversation_id FROM tickets WHERE customer_id = ? ORDER BY rowid DESC LIMIT 1",
                       (customer_id,)).fetchone()
    if row is None:
        return []
    conversation = row["conversation_id"] or row["ticket_id"]
    # customer_id in the query too, so a reference can never pull in someone else's tickets
    rows = conn.execute("SELECT * FROM tickets WHERE customer_id = ? AND (conversation_id = ? OR ticket_id = ?) "
                        "ORDER BY rowid DESC LIMIT ?", (customer_id, conversation, conversation, MAX_RESTORED)).fetchall()
    return [_view(graph, r["ticket_id"], dict(r)) for r in reversed(rows)]


def pending_approvals(graph, conn) -> list[dict]:
    rows = conn.execute("SELECT * FROM tickets WHERE status = 'awaiting_approval' ORDER BY created_at").fetchall()
    return [_view(graph, r["ticket_id"], dict(r)) for r in rows]


def _latest_recent(conn, customer_id: str):
    # the customer's newest ticket, if it's recent enough to count as the same conversation
    row = conn.execute("SELECT ticket_id, customer_id, conversation_id, outcome, status, order_id, "
                       "created_at >= datetime('now', ?) AS recent "
                       "FROM tickets WHERE customer_id = ? ORDER BY rowid DESC LIMIT 1",
                       (f"-{config.FOLLOW_UP_MINUTES} minutes", customer_id)).fetchone()
    return row if row is not None and row["recent"] else None


def _open_question(graph, row) -> str | None:
    # only if the latest ticket ended by asking them something
    if row is None or row["outcome"] != "ask_for_info":
        return None
    # a long back and forth stops being one request, start fresh instead
    if len(graph.get_state(_config(row["ticket_id"])).values.get("message", "")) > 3000:
        return None
    return row["ticket_id"]


def _outcome(row) -> str | None:
    return "awaiting_approval" if row["status"] == "awaiting_approval" else row["outcome"]


def _previous(graph, conn, row) -> dict:
    # what we last told them in this chat, so "why?" or "when will I get it?" still knows what it's about
    if row is None:
        return {}
    previous = {"outcome": _outcome(row)}
    # the last order we talked about can be a few messages back, "thanks" then "when will I get the money?".
    # a ticket row only gets an order once a lookup found it on their account
    about = conn.execute("SELECT ticket_id, outcome, status, order_id FROM tickets WHERE customer_id = ? "
                         "AND conversation_id = ? AND order_id IS NOT NULL ORDER BY rowid DESC LIMIT 1",
                         (row["customer_id"], row["conversation_id"] or row["ticket_id"])).fetchone()
    if about is not None:
        case = graph.get_state(_config(about["ticket_id"])).values.get("case") or {}
        previous |= {"order_id": about["order_id"], "order_outcome": _outcome(about),
                     "reason": case.get("reason", "unknown")}
    return previous


def _pending_interrupt(graph, ticket_id: str) -> dict | None:
    snapshot = graph.get_state(_config(ticket_id))
    for task in snapshot.tasks:
        for intr in task.interrupts:
            return intr.value
    return None


def _view(graph, ticket_id: str, row: dict) -> dict:
    values = graph.get_state(_config(ticket_id)).values
    approval = _pending_interrupt(graph, ticket_id)
    return {
        **row,
        "message": values.get("message"),
        "reply": values.get("reply"),
        "citations": values.get("citations", []),
        "approval_request": approval,
        "steps": explain(values, approval),
    }


def _sync(graph, conn, ticket_id: str, trace_dir: Path | None) -> dict:
    snapshot = graph.get_state(_config(ticket_id))
    values = snapshot.values
    approval = _pending_interrupt(graph, ticket_id)
    status = "awaiting_approval" if approval else "closed"
    outcome = None if approval else values.get("outcome")
    # which order this ended up being about, only once a lookup found it on their account. that's what
    # lets the customer's order list show a refund waiting for a lead or turned down
    order_id = approval["order_id"] if approval else (values.get("facts") or {}).get("order_id")
    note = next((e["note"] for e in values.get("tool_log", []) if e.get("note")), None)
    conn.execute("UPDATE tickets SET status = ?, outcome = ?, order_id = ?, lead_note = ?, updated_at = datetime('now') "
                 "WHERE ticket_id = ?", (status, outcome, order_id, note, ticket_id))
    conn.commit()
    if trace_dir is not None:
        _write_trace(trace_dir, ticket_id, values, status)
    return get_ticket(graph, conn, ticket_id)


def _write_trace(trace_dir: Path, ticket_id: str, values: dict, status: str) -> None:
    trace_dir.mkdir(parents=True, exist_ok=True)
    record = {k: values.get(k) for k in TRACE_FIELDS} | {"status": status}
    with open(trace_dir / f"{ticket_id}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")
