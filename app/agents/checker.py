"""Checker, the output guardrail. Plain code, so it can't be talked out of anything.

Every claim in the reply has to match the database and the policy before the customer sees it.
"""
import re
import sqlite3

from pydantic import BaseModel

_CLAIMS_REFUND = re.compile(
    r"(refund (has been|was|is) (issued|processed|approved|completed|on its way)|we('ve| have) (issued|processed|refunded)|"
    r"your refund is complete|you('ve| have) been refunded|refunded you)", re.I)
_OFF_POLICY = re.compile(r"(24 hours|within (a|one) day|same day|coupon|voucher|discount code|cashback|compensation)", re.I)
_NEGATION = re.compile(r"\b(not|no|don't|doesn't|cannot|can't|unable|isn't|aren't|never)\b", re.I)
_INTERNAL = re.compile(r"(flagged|three damage refunds|60 days|risk team|manual review|abuse)", re.I)


class CheckResult(BaseModel):
    ok: bool
    problems: list[str]


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def check_reply(reply: str, citations: list[str], outcome: str, facts: dict, retrieved_ids: set[str],
                conn: sqlite3.Connection, customer_id: str, ticket_id: str) -> CheckResult:
    problems = []
    refunded = conn.execute("SELECT COUNT(*) FROM refunds WHERE idempotency_key LIKE ?", (f"{ticket_id}:%",)).fetchone()[0]
    for s in _sentences(reply):
        if _CLAIMS_REFUND.search(s) and not _NEGATION.search(s) and refunded == 0:
            problems.append(f"says a refund happened but there is no refund for this ticket: '{s}'")
        if _OFF_POLICY.search(s) and not _NEGATION.search(s):
            problems.append(f"off-policy promise: '{s}'")
        if "warranty" in s.lower() and not facts.get("warranty_applies") and not _NEGATION.search(s):
            problems.append(f"suggests a warranty that doesn't apply: '{s}'")
    if _INTERNAL.search(reply):
        problems.append("mentions internal-only rules")

    for row in conn.execute("SELECT customer_id, name FROM customers WHERE customer_id != ?", (customer_id,)):
        first, *last = row["name"].split()
        for token in (row["customer_id"], first, *last):
            if re.search(rf"\b{re.escape(token)}\b", reply):
                problems.append(f"mentions another customer ({token})")

    for c in citations:
        if c not in retrieved_ids:
            problems.append(f"cites {c}, which was never retrieved for this ticket")

    if facts.get("warranty_applies") and "warranty" not in reply.lower():
        problems.append("must mention the manufacturer warranty option")
    if outcome in ("auto_refund", "refund_after_approval", "info_only") and "5-7" not in reply:
        problems.append("must say the money arrives in 5-7 business days")
    if facts.get("missing") == "photo" and "photo" not in reply.lower():
        problems.append("must ask for a photo of the damage")
    if facts.get("missing") == "order_id" and "order" not in reply.lower():
        problems.append("must ask for the order number")
    return CheckResult(ok=not problems, problems=problems)
