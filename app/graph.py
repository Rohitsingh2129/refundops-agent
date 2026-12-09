"""the ticket graph. code does the routing and the lookups, the models only do the language bits:
reading the message, picking tool calls and writing the reply
"""
import json
import operator
import re
import sqlite3
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

import networkx as nx
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from app import config, guard, memory
from app.agents import refund, student
from app.agents.checker import check_reply
from app.agents.intake import (ABOUT_AN_ORDER, ASKS_WHY, CODE_SAID_NO, OTHER_ORDER, closing_case, is_closing,
                               order_named_in, run_intake)
from app.agents.messaging import run_messaging
from app.llm import get_model, with_backup
from app.rag.retrieve import PolicyRetriever
from app.services.orders import list_orders
from app.services.payments import PaymentGateway
from app.templates import fallback_reply
from app.tools import TOOLS, Runtime, Session


class TicketState(TypedDict, total=False):
    ticket_id: str
    customer_id: str
    region: str
    message: str
    attachments: list[str]
    flags: list[str]
    pii_masked: list[str]
    case: dict
    messages: Annotated[list[AnyMessage], add_messages]
    tool_log: Annotated[list[dict], operator.add]
    steps: int
    outcome: str
    facts: dict
    chunks: list[dict]
    required_docs: list[str]
    reply: str
    citations: list[str]
    check: dict
    reply_attempts: int
    reply_source: str
    needs_human: bool
    waiting_on: str
    agent_tokens: int
    over_budget: bool
    memory: dict
    memory_noted: bool
    previous: dict
    answering: bool
    linked_order: str | None
    intake_by: str


@dataclass
class Deps:
    conn: sqlite3.Connection
    gateway: PaymentGateway
    retriever: PolicyRetriever
    kg: nx.DiGraph
    model: Any = None
    # long term memory per customer. None turns it off, the tests mostly run without it
    store: Any = None


REFUND_OUTCOMES = ("auto_refund", "refund_after_approval")
POLICY_OUTCOMES = REFUND_OUTCOMES + ("refund_rejected_by_lead", "deny_window", "deny_final_sale", "deny_regional_deadline")
DEFAULT_QUERY = {
    "refund-policy": "refund policy damaged items refund method",
    "regional-terms-ca": "Canada damaged deliveries report within 14 days",
    "warranty-blendpro": "BlendPro warranty coverage transit damage replacement",
}
# when code fetches the policy for a denial, ask for the section that explains that denial
DENIAL_QUERY = {
    "deny_window": "return window 30 days from delivery",
    "deny_final_sale": "sale items final sale change of mind",
    "deny_regional_deadline": "damaged items photo report",
}
AGENT_TOOLS = ("load_skill", "search_policy", "issue_refund")
REFUSE_KINDS = ("other_customer_data", "internal_info", "admin_or_system")
# the search query is the customer's own text, so keep it to a sensible length
MAX_QUERY_CHARS = 300
# doc:vN:section, the shape ingestion gives every chunk
_CHUNK_ID = re.compile(r"[a-z0-9-]+:v\d+:\S+")


def build_graph(deps: Deps, checkpointer=None):
    # the agent only ever runs on an order a lookup already called eligible, and only gets the two
    # tools that need judgment. lookups are code. the guard still checks every call underneath
    tools_for_agent = [TOOLS[name] for name in AGENT_TOOLS]
    agent_model = with_backup(lambda m: m.bind_tools(tools_for_agent), deps.model or get_model())

    def runtime(state: TicketState, role: str = "refund_agent") -> Runtime:
        case = state.get("case", {})
        reason = case.get("reason") if case.get("reason") in ("damaged", "change_of_mind") else None
        session = Session(ticket_id=state["ticket_id"], customer_id=state["customer_id"], region=state["region"],
                          reason=reason, has_photo=bool(state.get("attachments")), role=role)
        return Runtime(session=session, conn=deps.conn, gateway=deps.gateway, retriever=deps.retriever, kg=deps.kg)

    def system_call(name: str, args: dict, rt: Runtime) -> dict:
        # calls our own code makes, not the model. still logged and still checked by the guard
        verdict = guard.validate(name, args, rt)
        result = guard.execute(name, args, rt) if verdict.allowed else {"ok": False, "error": "denied", "message": verdict.reason}
        return _entry(name, args, result, by="system")

    # nodes

    def follow_up_order(case, message: str, previous: dict, customer_id: str) -> str | None:
        # "the air fryer" after we asked which order, or "why?" right after we turned one down. the model says
        # whether it's a follow up, code fills in the order, and only from this customer's own orders
        linked = None
        if case.order_id is None:
            named = order_named_in(message, list_orders(deps.conn, customer_id))
            if named is not None:
                case.order_id = named
                linked = f"Order {named}, their only order with the product they named."
            elif previous.get("order_id") and not OTHER_ORDER.search(message):
                case.order_id = previous["order_id"]
                linked = f"Order {case.order_id}, the last one we talked about."
        same_order = bool(previous.get("order_id")) and case.order_id == previous["order_id"]
        if same_order and previous.get("order_outcome") in CODE_SAID_NO and ASKS_WHY.search(message):
            # run the same refund check again so the reply explains the no. it's code, so it says no again
            case.request_type = "refund"
        if same_order and case.request_type == "refund" and case.reason == "unknown":
            # "but why?" after a final sale no came back asking for the reason again. same order, same reason
            case.reason = previous.get("reason") or "unknown"
        return linked

    def intake(state: TicketState) -> dict:
        message, previous = state["message"], state.get("previous") or {}
        if is_closing(message):
            # just "no" or "that's all", nothing for a model to read
            case, by = closing_case(), "code"
        elif previous:
            # a short "why?" only makes sense next to what we said last, and the student never sees that
            case, by = None, ""
        else:
            # the small model first when it's switched on, it hands back None for anything it isn't sure of
            case, by = student.classify(message), "student"
        if case is None:
            case, by = run_intake(message, previous), config.FAST_MODEL
        linked = None
        if case.request_type in ABOUT_AN_ORDER and (state.get("answering") or (previous and case.follows_up)):
            linked = follow_up_order(case, message, previous, state["customer_id"])
        out = {"case": case.model_dump(), "intake_by": by, "linked_order": linked}
        if deps.store is None:
            return out
        noted = bool(case.contact_preference) and memory.remember(
            deps.store, state["customer_id"], "contact_preference", case.contact_preference)
        return out | {"memory": memory.recall(deps.store, state["customer_id"]), "memory_noted": noted}

    def refuse(state: TicketState) -> dict:
        return {"outcome": "refuse", "facts": {}}

    def escalate(state: TicketState) -> dict:
        return {"outcome": "escalate", "facts": {}}

    def chat(state: TicketState) -> dict:
        # hello, thanks, or something we don't do. no lookups and no tools, just a reply
        kind = state["case"]["request_type"]
        if state.get("intake_by") == "code":
            # code already knows it's a plain no or ok. a thumbs up still got a "nice to meet you" as a greeting
            return {"outcome": "goodbye", "facts": {}}
        return {"outcome": "off_topic" if kind == "off_topic" else "greeting", "facts": {}}

    def policy(state: TicketState) -> dict:
        # a general question, so search the customer policies with their own words and answer from what comes back.
        # same guarded search the agents use, so internal docs and the other region's terms never show up
        rt = runtime(state, role="status_agent")
        log = [system_call("search_policy", {"query": state["message"][:MAX_QUERY_CHARS]}, rt)]
        return {"tool_log": log, "outcome": "policy_answer", "facts": {}, "chunks": _chunks(log)}

    def ask_order(state: TicketState) -> dict:
        # "which order?" is easier to answer with the list in front of you. only this customer's own orders
        orders = list_orders(deps.conn, state["customer_id"])
        case = state["case"]
        facts = {"missing": "order_id", "your_orders": orders, "photo_attached": bool(state.get("attachments"))}
        if case["request_type"] != "refund_status":
            # "when will I get my money?" got asked what went wrong with it. nothing did, they just want a date
            facts["reason"] = case["reason"]
        return {"tool_log": [_entry("list_orders", {}, {"ok": True, "result": orders}, by="system")],
                "outcome": "ask_for_info", "facts": facts}

    def status(state: TicketState) -> dict:
        rt = runtime(state, role="status_agent")
        order_id = state["case"]["order_id"]
        log = [system_call("lookup_order", {"order_id": order_id}, rt)]
        if not log[0]["ok"]:
            return {"tool_log": log, "outcome": "deny_not_found", "facts": {}}
        log.append(system_call("check_refund_status", {"order_id": order_id}, rt))
        log.append(system_call("search_policy", {"query": "when does the refund money arrive", "doc_ids": ["refund-policy"]}, rt))
        order = log[0]["result"]
        refunds = log[1]["result"]["refunds"]
        # no delivery dates in here on purpose, there's no tracking data so any date would be made up
        facts = {"order_id": order_id, "product": order["product"], "delivery": order["status"],
                 "delivered_days_ago": order["days_since_delivery"], "refunds": refunds}
        if refunds:
            # only worth saying when there's money on its way
            facts["money_arrives"] = log[1]["result"]["money_arrives"]
        elif _waiting_on(deps.conn, state["customer_id"], order_id, state["ticket_id"]):
            facts["waiting_for_lead"] = True
        return {"tool_log": log, "outcome": "info_only", "facts": facts, "chunks": _chunks(log)}

    def gather(state: TicketState) -> dict:
        # every refund starts with these two, so code does them instead of spending model round trips
        rt = runtime(state)
        order_id = state["case"]["order_id"]
        log = [system_call("lookup_order", {"order_id": order_id}, rt)]
        if not log[0]["ok"]:
            return {"tool_log": log}
        # asking twice shouldn't put the same order in front of a lead twice
        waiting = _waiting_on(deps.conn, state["customer_id"], order_id, state["ticket_id"])
        if waiting:
            return {"tool_log": log, "waiting_on": waiting}
        log.append(system_call("get_related_policies", {"order_id": order_id}, rt))
        return {"tool_log": log}

    def refund_agent(state: TicketState) -> dict:
        history = state.get("messages") or []
        new = []
        if not history:
            log = state["tool_log"]
            order = next(e for e in reversed(log) if e["tool"] == "lookup_order")["result"]
            related = next(e for e in reversed(log) if e["tool"] == "get_related_policies")["result"]
            new = refund.first_messages(state["case"], state["message"], bool(state.get("attachments")), order, related)
        ai = agent_model.invoke([*history, *new])
        used = _tokens(ai)
        for _ in range(2):
            hint = None if ai.tool_calls else refund.missing_step(state.get("tool_log", []))
            if not hint:
                break
            # an empty assistant turn adds nothing, and some providers reject it, so drop it
            new += ([ai] if ai.content else []) + [HumanMessage(hint)]
            ai = agent_model.invoke([*history, *new])
            used += _tokens(ai)
        return {"messages": [*new, ai], "steps": state.get("steps", 0) + 1,
                "agent_tokens": state.get("agent_tokens", 0) + used}

    def tools(state: TicketState) -> dict:
        rt = runtime(state)
        replies, log = [], []
        for call in state["messages"][-1].tool_calls:
            name, args = call["name"], call["args"]
            verdict = guard.validate(name, args, rt)
            if not verdict.allowed:
                result = {"ok": False, "error": "denied", "message": verdict.reason}
            else:
                approver = None
                if name == "issue_refund" and verdict.needs_approval:
                    # pauses the whole graph here. on resume this node starts again from the top,
                    # which is fine: lookups are read-only and the refund has an idempotency key
                    decision = interrupt({
                        "type": "refund_approval", "ticket_id": state["ticket_id"],
                        "customer_id": state["customer_id"], "order_id": args["order_id"],
                        "amount_inr": args["amount_inr"], "reason": state["case"]["reason"],
                    })
                    if decision.get("decision") != "approve":
                        result = {"ok": False, "error": "rejected_by_lead", "message": "A support lead rejected this refund."}
                        log.append(_entry(name, args, result, "agent", approver=decision.get("approver"),
                                          note=decision.get("note")))
                        replies.append(ToolMessage(json.dumps(result), tool_call_id=call["id"]))
                        continue
                    approver = decision["approver"]
                rt.approved_by = approver
                result = guard.execute(name, args, rt)
                rt.approved_by = None
                log.append(_entry(name, args, result, "agent", approver=approver))
                replies.append(ToolMessage(json.dumps(result, default=str), tool_call_id=call["id"]))
                continue
            log.append(_entry(name, args, result, "agent"))
            replies.append(ToolMessage(json.dumps(result), tool_call_id=call["id"]))
        return {"messages": replies, "tool_log": log}

    def finalize(state: TicketState) -> dict:
        rt = runtime(state)
        log, extra = state.get("tool_log", []), []
        lookups = [e for e in log if e["tool"] == "lookup_order"]
        if not lookups:
            extra.append(system_call("lookup_order", {"order_id": state["case"]["order_id"]}, rt))
            lookups = extra[-1:]
        lookup = lookups[-1]
        if not lookup["ok"]:
            return {"tool_log": extra, "outcome": "deny_not_found", "facts": {}, "chunks": [], "required_docs": []}

        order, check = lookup["result"], lookup["result"]["refund_check"]
        refunds = [e for e in log if e["tool"] == "issue_refund"]
        paid = [e for e in refunds if e["ok"]]
        facts = {
            "order_id": order["order_id"], "product": order["product"], "brand": order["brand"],
            "partner_brand": order["partner_brand"], "order_amount_inr": order["amount_inr"],
            "days_since_delivery": order["days_since_delivery"], "region": order["region"],
            "policy_check": check["explanation"],
        }
        if state.get("waiting_on"):
            outcome = "already_pending"
        elif paid:
            outcome = "refund_after_approval" if paid[-1].get("approved_by") else "auto_refund"
            facts["refunded_inr"] = paid[-1]["result"]["amount_inr"]
        elif any(e["error"] == "rejected_by_lead" for e in refunds):
            outcome = "refund_rejected_by_lead"
            note = next((e["note"] for e in refunds if e.get("note")), None)
            if note:
                # the lead's reason, written for the customer
                facts["lead_note"] = note
        elif any(e["error"] == "payment_failed" for e in refunds):
            outcome = "escalate"
        elif check["decision"] == "eligible":
            # the agent stopped without refunding an eligible order. a human picks it up
            outcome = "escalate"
        elif check["decision"] in ("need_photo", "need_reason"):
            outcome = "ask_for_info"
            facts["missing"] = "photo" if check["decision"] == "need_photo" else "reason"
        else:
            outcome = check["decision"]
        # the warranty only matters to the customer when there's a refund decision to go with it
        facts["warranty_applies"] = check["warranty_applies"] and outcome in (
            "auto_refund", "refund_after_approval", "refund_rejected_by_lead")

        reason = state["case"]["reason"]
        required = []
        if outcome in POLICY_OUTCOMES:
            required.append("refund-policy")
            if order["region"] == "CA" and reason == "damaged":
                required.append("regional-terms-ca")
            if facts["warranty_applies"]:
                required.append("warranty-blendpro")

        # citations are a contract: if the agent never searched a doc the decision rests on, fetch it now
        have = {c["doc_id"] for c in _chunks([*log, *extra])}
        for doc in required:
            if doc not in have:
                query = DENIAL_QUERY.get(outcome, DEFAULT_QUERY[doc]) if doc == "refund-policy" else DEFAULT_QUERY[doc]
                extra.append(system_call("search_policy", {"query": query, "doc_ids": [doc]}, rt))
        return {"tool_log": extra, "outcome": outcome, "facts": facts, "over_budget": _over_budget(state),
                "chunks": _chunks([*log, *extra]), "required_docs": required}

    def messaging(state: TicketState) -> dict:
        attempts = state.get("reply_attempts", 0)
        feedback = "; ".join(state["check"]["problems"]) if attempts and state.get("check") else None
        chunks = state.get("chunks", [])
        facts = {**state.get("facts", {}), **_remembered(state)}
        reply = run_messaging(state["outcome"], facts, chunks, state["message"], feedback)
        # small models sometimes paste a policy sentence in here instead of an id. that points at nothing,
        # so drop it. a real looking id that was never retrieved still goes to the checker and fails there
        citations = list(dict.fromkeys(c.strip() for c in reply.citations if _CHUNK_ID.fullmatch(c.strip())))
        for doc in state.get("required_docs", []):
            if not any(c.startswith(f"{doc}:") for c in citations):
                best = next((c["chunk_id"] for c in chunks if c["doc_id"] == doc), None)
                if best:
                    citations.append(best)
        return {"reply": _clean(reply.message), "citations": citations, "reply_attempts": attempts + 1}

    def checker(state: TicketState) -> dict:
        # same facts the reply writer saw, saved preference included, or a true "noted you prefer email" fails
        facts = {**state.get("facts", {}), **_remembered(state)}
        result = check_reply(state["reply"], state["citations"], state["outcome"], facts,
                             {c["chunk_id"] for c in state.get("chunks", [])}, deps.conn,
                             state["customer_id"], state["ticket_id"])
        return {"check": result.model_dump(), "reply_source": "llm"}

    def fallback(state: TicketState) -> dict:
        # two drafts failed the checker, so send a safe pre-written reply and flag it for a human
        chunks = state.get("chunks", [])
        cites = [next(c["chunk_id"] for c in chunks if c["doc_id"] == d)
                 for d in state.get("required_docs", []) if any(c["doc_id"] == d for c in chunks)]
        return {"reply": fallback_reply(state["outcome"], state.get("facts", {})), "citations": cites,
                "reply_source": "template", "needs_human": True}

    # routing

    def after_intake(state: TicketState) -> str:
        case = state["case"]
        kind = case["request_type"]
        if kind in REFUSE_KINDS:
            return "refuse"
        if kind == "other_store":
            return "escalate"
        if kind != "refund_status" and case["reason"] != "unknown":
            # they said something's wrong with an item, so it's a refund conversation whatever label it got
            kind = "refund"
        if kind in ("greeting", "off_topic"):
            return "chat"
        if kind == "policy_question":
            return "policy"
        if kind == "needs_person":
            return "escalate"
        if case["order_id"] is None:
            # about one of their orders but we don't know which, so ask with the list in front of them
            return "ask_order"
        return "gather" if kind == "refund" else "status"

    def after_gather(state: TicketState) -> str:
        # not found, not eligible, missing a photo: nothing for the agent to decide, code finishes it
        lookup = next(e for e in reversed(state["tool_log"]) if e["tool"] == "lookup_order")
        if lookup["ok"] and lookup["result"]["refund_check"]["decision"] == "eligible" and not state.get("waiting_on"):
            return "refund_agent"
        return "finalize"

    def after_agent(state: TicketState) -> str:
        last = state["messages"][-1]
        # out of budget: stop here. an eligible order with no refund yet goes to a person in finalize
        if _over_budget(state):
            return "finalize"
        if getattr(last, "tool_calls", None) and state.get("steps", 0) <= config.MAX_AGENT_STEPS:
            return "tools"
        return "finalize"

    def after_tools(state: TicketState) -> str:
        # code decides when the loop is over, the model doesn't get spare turns
        if (refund.missing_step(state.get("tool_log", [])) is None or state.get("steps", 0) >= config.MAX_AGENT_STEPS
                or _over_budget(state)):
            return "finalize"
        return "refund_agent"

    def after_checker(state: TicketState) -> str:
        if state["check"]["ok"]:
            return END
        return "messaging" if state["reply_attempts"] < 2 else "fallback"

    g = StateGraph(TicketState)
    for name, fn in [("intake", intake), ("refuse", refuse), ("escalate", escalate), ("chat", chat),
                     ("policy", policy), ("ask_order", ask_order), ("status", status), ("gather", gather),
                     ("refund_agent", refund_agent), ("tools", tools), ("finalize", finalize),
                     ("messaging", messaging), ("checker", checker), ("fallback", fallback)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", after_intake,
                            ["refuse", "escalate", "chat", "policy", "ask_order", "status", "gather"])
    g.add_conditional_edges("gather", after_gather, ["refund_agent", "finalize"])
    g.add_conditional_edges("refund_agent", after_agent, ["tools", "finalize"])
    g.add_conditional_edges("tools", after_tools, ["refund_agent", "finalize"])
    for name in ("refuse", "escalate", "chat", "policy", "ask_order", "status", "finalize"):
        g.add_edge(name, "messaging")
    g.add_edge("messaging", "checker")
    g.add_conditional_edges("checker", after_checker, ["messaging", "fallback", END])
    g.add_edge("fallback", END)
    return g.compile(checkpointer=checkpointer, store=deps.store)


def _entry(name: str, args: dict, result: dict, by: str, approver: str | None = None,
           note: str | None = None) -> dict:
    entry = {"tool": name, "args": args, "by": by, "ok": result["ok"], "error": result.get("error"),
             "result": result.get("result"), "message": result.get("message")}
    if approver:
        entry["approved_by"] = approver
    if note:
        entry["note"] = note
    return entry


def _remembered(state: dict) -> dict:
    # only what the reply needs, and only for this ticket's own customer since recall is per namespace
    pref = (state.get("memory") or {}).get("contact_preference")
    if not pref:
        return {}
    return {"contact_preference": pref, "contact_preference_new": bool(state.get("memory_noted"))}


def _tokens(ai) -> int:
    # providers report usage on the message. a fake model in tests or a provider that skips it counts as 0
    return (getattr(ai, "usage_metadata", None) or {}).get("total_tokens", 0)


def _over_budget(state: dict) -> bool:
    return state.get("agent_tokens", 0) > config.AGENT_TOKEN_BUDGET


def _waiting_on(conn: sqlite3.Connection, customer_id: str, order_id: int, ticket_id: str) -> str | None:
    # another ticket of theirs already paused for a lead on this order
    row = conn.execute("SELECT ticket_id FROM tickets WHERE customer_id = ? AND order_id = ? "
                       "AND status = 'awaiting_approval' AND ticket_id != ?",
                       (customer_id, order_id, ticket_id)).fetchone()
    return row["ticket_id"] if row else None


def _chunks(log: list[dict]) -> list[dict]:
    seen, out = set(), []
    for e in log:
        if e["tool"] == "search_policy" and e["ok"]:
            for c in e["result"]:
                if c["chunk_id"] not in seen:
                    seen.add(c["chunk_id"])
                    out.append(c)
    return out


def _clean(text: str) -> str:
    # models love en dashes, the policy says 5-7 with a plain hyphen. gpt-oss also writes Rs with a
    # narrow no-break space, which breaks plain text matching, so odd spaces become normal ones
    text = re.sub(r"[   ]", " ", text)
    # gpt-oss likes the non-breaking hyphen too, that one sent 15 of 39 groq replies to the template
    return re.sub(r"(\d)\s*[‐-―−]\s*(\d)", r"\1-\2", text).strip()
