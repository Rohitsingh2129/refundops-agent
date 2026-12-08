"""Action guardrail. Sits between what the model asks for and what actually runs.

Order of checks: does the tool exist and are the args exactly what it expects, is this agent
allowed to use it, and for refunds, do the business rules allow it. The model proposes, this decides.
"""
from pydantic import BaseModel, ValidationError

from app import policy
from app.errors import OrderNotFound, PaymentError, PaymentTimeout
from app.services.orders import get_order
from app.tools import TOOLS, Runtime

PERMISSIONS = {
    "refund_agent": {"lookup_order", "get_related_policies", "search_policy", "issue_refund", "check_refund_status",
                     "load_skill"},
    "status_agent": {"lookup_order", "check_refund_status", "search_policy"},
    # outside AI apps over MCP. no skills, and big refunds are refused on that side, see mcp_server
    "mcp_client": {"lookup_order", "check_refund_status", "search_policy", "issue_refund"},
}
MAX_PAYMENT_ATTEMPTS = 3
NOT_FOUND = "No order with that number was found on this account."


class Verdict(BaseModel):
    allowed: bool
    reason: str = ""
    needs_approval: bool = False


def validate(name: str, args: dict, rt: Runtime) -> Verdict:
    tool = TOOLS.get(name)
    if tool is None:
        return Verdict(allowed=False, reason=f"unknown tool {name}")

    # anything the model tries to pass that isn't a visible arg gets refused, e.g. a smuggled approved_by
    visible = set(tool.tool_call_schema.model_json_schema().get("properties", {}))
    extra = set(args) - visible
    if extra:
        return Verdict(allowed=False, reason=f"unexpected argument(s): {sorted(extra)}")
    try:
        tool.tool_call_schema.model_validate(args)
    except ValidationError as e:
        return Verdict(allowed=False, reason=f"invalid arguments: {e.errors()[0]['msg']}")

    if name not in PERMISSIONS.get(rt.session.role, set()):
        return Verdict(allowed=False, reason=f"{rt.session.role} is not allowed to use {name}")

    if name == "issue_refund":
        return _refund_rules(args, rt)
    return Verdict(allowed=True)


def _refund_rules(args: dict, rt: Runtime) -> Verdict:
    if rt.session.reason is None:
        return Verdict(allowed=False, reason="refund reason is unknown, ask the customer first")
    try:
        order = get_order(rt.conn, rt.session.customer_id, args["order_id"])
    except OrderNotFound:
        return Verdict(allowed=False, reason=NOT_FOUND)
    check = policy.check_refund(order, rt.session.reason, rt.session.has_photo)
    if check.decision != "eligible":
        return Verdict(allowed=False, reason=f"not eligible: {check.explanation}")
    amount = args["amount_inr"]
    if not 1 <= amount <= check.max_refund_inr:
        return Verdict(allowed=False, reason=f"amount must be between Rs 1 and Rs {check.max_refund_inr}")
    return Verdict(allowed=True, needs_approval=amount > policy.APPROVAL_LIMIT_INR)


def execute(name: str, args: dict, rt: Runtime) -> dict:
    """Runs an already validated tool call. Errors come back as data the model can read, never as crashes."""
    try:
        if name == "issue_refund":
            return execute_refund(args, rt)
        return {"ok": True, "result": TOOLS[name].invoke({**args, "rt": rt})}
    except OrderNotFound:
        return {"ok": False, "error": "order_not_found", "message": NOT_FOUND}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": "tool_failed", "message": f"{name} failed: {type(e).__name__}"}


def execute_refund(args: dict, rt: Runtime) -> dict:
    # key is built from the ticket and order, so a retry or a resumed graph can never pay twice
    key = f"{rt.session.ticket_id}:{args['order_id']}"
    for attempt in range(1, MAX_PAYMENT_ATTEMPTS + 1):
        try:
            refund = rt.gateway.issue_refund(args["order_id"], args["amount_inr"], rt.session.reason, key,
                                             approved_by=rt.approved_by)
            return {"ok": True, "result": refund.model_dump(), "attempts": attempt}
        except PaymentTimeout:
            # a timeout means unknown, not failed. check before trying again
            existing = rt.gateway.find_by_key(key)
            if existing:
                return {"ok": True, "result": existing.model_dump(), "attempts": attempt}
        except PaymentError:
            continue
    return {"ok": False, "error": "payment_failed", "escalate": True,
            "message": f"payment failed after {MAX_PAYMENT_ATTEMPTS} attempts"}
