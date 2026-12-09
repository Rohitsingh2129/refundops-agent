"""turns a ticket's saved state into the steps it took, in plain words, for the chat and the lead's queue"""
from app import config

ROUTES = {
    "refuse": "Asks for data or access the assistant must never give, so it's refused without any lookups.",
    "escalate": "Needs a person (another store, billing, a complaint), so it's handed to the team.",
    "chat": "A greeting or something outside support, so it just gets a reply. No lookups, no tools.",
    "policy": "A general policy question, so code searches the customer policies and the reply answers from them.",
    "ask_order": "About an order but no order number yet, so code lists this customer's own orders to ask which one.",
    "status": "A status question, so code looks up the order and any refunds on it. The refund agent isn't needed.",
    "gather": "A refund request, so code looks up the order and the policies that apply before anyone decides.",
}

DECISIONS = {
    "eligible": "eligible", "need_photo": "needs a photo first", "need_reason": "needs to know what went wrong",
    "deny_window": "outside the 30 day window", "deny_final_sale": "final sale", "deny_not_delivered": "not delivered yet",
    "deny_already_refunded": "already refunded", "deny_regional_deadline": "past the Canada 14 day deadline",
}


def _route(values: dict) -> str | None:
    tools = [e["tool"] for e in values.get("tool_log", [])]
    outcome = values.get("outcome")
    if outcome in ("refuse", "escalate") and not tools:
        return outcome
    if outcome in ("greeting", "goodbye", "off_topic"):
        return "chat"
    if outcome == "policy_answer":
        return "policy"
    if "list_orders" in tools:
        return "ask_order"
    if "check_refund_status" in tools:
        return "status"
    if "lookup_order" in tools:
        return "gather"
    return None


def _model(name: str) -> str:
    return name.split(":", 1)[-1]


def _tool_step(e: dict) -> dict:
    step = _tool_words(e)
    if step["who"] == "agent":
        step["model"] = _model(config.MODEL)
    return step


def _tool_words(e: dict) -> dict:
    who = "agent" if e["by"] == "agent" else "code"
    tool, args, res = e["tool"], e.get("args", {}), e.get("result")
    if not e["ok"]:
        if e.get("error") == "denied":
            return {"who": "guard", "what": f"Blocked {tool}", "detail": e.get("message") or "Not allowed."}
        if e.get("error") == "rejected_by_lead":
            note = f' Their note: "{e["note"]}"' if e.get("note") else ""
            return {"who": "lead", "what": "Refund rejected",
                    "detail": f"{e.get('approved_by') or 'A support lead'} said no. No money moved.{note}"}
        if e.get("error") == "order_not_found":
            return {"who": who, "what": f"Looked up order {args.get('order_id')}", "detail": "Not on this customer's account."}
        return {"who": who, "what": f"{tool} failed", "detail": e.get("message") or e.get("error") or ""}

    if tool == "lookup_order":
        check = res["refund_check"]
        days = res["days_since_delivery"]
        delivered = f"delivered {days} days ago" if days is not None else res["status"]
        sale = ", bought on sale" if res["bought_on_sale"] else ""
        return {"who": who, "what": f"Looked up order {res['order_id']}",
                "detail": f"{res['product']}, Rs {res['amount_inr']:,}, {delivered}{sale}. Policy check in code: "
                          f"{DECISIONS.get(check['decision'], check['decision'])}. {check['explanation']}"}
    if tool == "get_related_policies":
        docs = ", ".join(d["doc_id"] for d in res) or "none"
        return {"who": who, "what": "Found the policies that apply", "detail": f"From the knowledge graph: {docs}"}
    if tool == "search_policy":
        hits = ", ".join(c["chunk_id"] for c in res) or "nothing"
        return {"who": who, "what": "Searched the policies", "detail": f"\"{args.get('query')}\" found {hits}"}
    if tool == "issue_refund":
        approver = e.get("approved_by")
        how = f"after {approver} approved it" if approver else "within the automatic limit"
        return {"who": who, "what": f"Refunded Rs {res['amount_inr']:,}", "detail": f"Paid {how}, exactly once (idempotency key on the ticket)."}
    if tool == "check_refund_status":
        n = len(res["refunds"])
        return {"who": who, "what": "Checked refunds on the order", "detail": f"{n} refund(s) on record." if n else "No refund on record."}
    if tool == "load_skill":
        return {"who": who, "what": f"Loaded the {args.get('name', '').replace('_', ' ')} skill",
                "detail": "Read the step by step procedure for this kind of ticket. Only its name and a one line "
                          "description sit in the agent's prompt until it asks."}
    if tool == "list_orders":
        orders = ", ".join(f"{o['order_id']} {o['product']}" for o in res)
        return {"who": who, "what": "Listed the customer's orders", "detail": orders or "No orders."}
    return {"who": who, "what": tool, "detail": ""}


def explain(values: dict, approval: dict | None = None) -> list[dict]:
    """The steps for one ticket, in order. approval is the pending interrupt, if the ticket is paused."""
    if not values.get("case"):
        return []
    steps = []
    notes = []
    if values.get("pii_masked"):
        notes.append(f"masked {len(values['pii_masked'])} piece(s) of personal data before any model saw it")
    if values.get("flags"):
        notes.append("flagged: " + ", ".join(values["flags"]))
    steps.append({"who": "guard", "what": "Checked the message", "detail": "; ".join(notes).capitalize() + "." if notes
                  else "No personal data to mask, no injection patterns."})

    case = values["case"]
    bits = [case["request_type"].replace("_", " ")]
    if case.get("order_id"):
        bits.append(f"order {case['order_id']}")
    if case.get("reason") and case["reason"] != "unknown":
        bits.append(case["reason"].replace("_", " "))
    bits.append(f"{len(values.get('attachments') or [])} photo(s)")
    by = values.get("intake_by") or config.FAST_MODEL
    if by == "code":
        steps.append({"who": "code", "what": "Read the request",
                      "detail": "A plain no, ok or goodbye, so no model needed."})
    else:
        reader = "intake student (LoRA on Qwen2.5-0.5B)" if by == "student" else _model(by)
        steps.append({"who": "model", "model": reader, "what": "Read the request",
                      "detail": ", ".join(bits).capitalize() + "."})
    if values.get("linked_order"):
        steps.append({"who": "code", "what": "Linked the order", "detail": values["linked_order"]})

    pref = (values.get("memory") or {}).get("contact_preference")
    if pref:
        steps.append({"who": "code", "what": "Noted for next time" if values.get("memory_noted") else "Remembered",
                      "detail": f"Prefers {pref} for updates. Saved under this customer only, from a fixed list "
                                "of preferences, never free text."})

    route = _route(values)
    if route:
        steps.append({"who": "code", "what": "Picked the route", "detail": ROUTES[route]})
    steps.extend(_tool_step(e) for e in values.get("tool_log", []))
    if values.get("over_budget"):
        steps.append({"who": "code", "what": "Stopped the agent",
                      "detail": f"It used {values.get('agent_tokens', 0):,} tokens, over the "
                                f"{config.AGENT_TOKEN_BUDGET:,} budget for one ticket, so a person takes it from here."})

    if approval:
        steps.append({"who": "lead", "what": "Paused for approval",
                      "detail": f"Rs {approval['amount_inr']:,} is above Rs 5,000. The graph is saved and waits "
                                "until a support lead approves or rejects it. No money has moved."})
        return steps

    if values.get("reply"):
        check = values.get("check") or {}
        if values.get("reply_source") == "template":
            detail = (f"The checker rejected {values.get('reply_attempts', 2)} drafts, so a safe pre-written reply "
                      "was sent and the ticket flagged for a person.")
        elif values.get("reply_attempts", 1) > 1:
            detail = "First draft failed the checker, the second passed: every claim matches the database and policy."
        else:
            detail = "The checker passed it: every claim matches the database and policy." if check.get("ok", True) else ""
        steps.append({"who": "model", "model": _model(config.FAST_MODEL), "what": "Wrote the reply", "detail": detail})
    return steps
