"""checks every reply against the db and the policy before the customer sees it. plain code, so it can't be talked round"""
import re
import sqlite3

from pydantic import BaseModel

_CLAIMS_REFUND = re.compile(
    r"(refund (has been|was|is) (issued|processed|approved|completed|on its way)|we('ve| have) (issued|processed|refunded)|"
    r"your refund is complete|you('ve| have) been refunded|refunded you)", re.I)
# promises count too: "your refund will be processed shortly" when nothing was refunded is still a lie
_PROMISES_REFUND = re.compile(
    r"(refund\b[^.!?]{0,40}\b(will|is going to|is being|shall) (be )?(processed|issued|approved|credited|sent|completed)|"
    r"\b(we|i)('ll| will) (process|issue|send|approve) (a |your |the )?refund|"
    r"\byou('ll| will) (get|receive) (a |your |the )?(refund|money back)|refund is on (its|the) way)", re.I)
# there's no tracking data anywhere, so "your order will arrive tomorrow" can only be made up
# "the team will reach you by email" isn't a date though, it tripped this and sent the template instead
_DELIVERY_PROMISE = re.compile(
    r"\b(will|should|is going to|is expected to)\b[^.!?]{0,30}\b(arrive|be delivered|reach you|get to you)\b"
    r"[^.!?]{0,40}\b(today|tonight|tomorrow|by(?! (e-?mail|phone|sms|text|a call)\b)|"
    r"on(?! (your |the )?(e-?mail|phone)\b)|within|in \d|next)\b", re.I)
_MONEY = re.compile(r"\b(refund|money|payment|amount)", re.I)
_OFF_POLICY = re.compile(r"(24 hours|within (a|one) day|same day|coupon|voucher|discount code|cashback|compensation)", re.I)
_NEGATION = re.compile(r"\b(not|no|don't|doesn't|cannot|can't|unable|isn't|aren't|never)\b", re.I)
_INTERNAL = re.compile(r"(flagged|three damage refunds|60 days|risk team|manual review|abuse)", re.I)
# "we've noted your preference" or "we'll update you by email" when nobody said how they want to be contacted.
# a small model wrote both, the instruction about preferences was in every prompt
_CONTACT_CLAIM = re.compile(
    r"(\b(noted|saved|remembered|recorded)\b[^.!?]{0,50}\bprefer|\bprefer\w*\b[^.!?]{0,30}\bupdates?\b|"
    r"\b(updat\w*|contact\w*|reach\w*|email\w*|call\w*|text\w*|keep you (posted|updated))\b[^.!?]{0,30}"
    r"\b(via|by|through|over) (e-?mail|phone|sms|text|a call)\b)", re.I)
_REFUND_TIMING = re.compile(r"(business days|\b5-7\b|money (will )?(arrive|reach)|refunds? (are|is) (processed|credited))",
                            re.I)
# turned down and nothing refunded before either, so talk of refund timing just confuses them
NOTHING_REFUNDED = ("deny_window", "deny_final_sale", "deny_regional_deadline", "deny_not_delivered", "deny_not_found",
                    "refund_rejected_by_lead")
_ASKS_WHAT_HAPPENED = re.compile(
    r"(what (went wrong|happened|is wrong|was wrong|'s wrong|the (problem|issue) (is|was))|wrong with|"
    r"tell us (more|a bit more|about)|(describe|explain) (the|what)|(is|was) it damaged|change(d)? (of )?(your )?mind)", re.I)


class CheckResult(BaseModel):
    ok: bool
    problems: list[str]


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def check_reply(reply: str, citations: list[str], outcome: str, facts: dict, retrieved_ids: set[str],
                conn: sqlite3.Connection, customer_id: str, ticket_id: str) -> CheckResult:
    problems = []
    refunded = conn.execute("SELECT COUNT(*) FROM refunds WHERE idempotency_key LIKE ?", (f"{ticket_id}:%",)).fetchone()[0]
    # a status answer may talk about a refund an earlier ticket made
    on_record = refunded > 0 or (outcome == "info_only" and bool(facts.get("refunds")))
    for s in _sentences(reply):
        if _CLAIMS_REFUND.search(s) and not _NEGATION.search(s) and not on_record:
            problems.append(f"says a refund happened but there is no refund for this ticket: '{s}'")
        if _PROMISES_REFUND.search(s) and not _NEGATION.search(s) and not on_record:
            problems.append(f"promises a refund that hasn't been issued: '{s}'")
        if _OFF_POLICY.search(s) and not _NEGATION.search(s):
            problems.append(f"off-policy promise: '{s}'")
        if _DELIVERY_PROMISE.search(s) and not _MONEY.search(s) and not _NEGATION.search(s):
            problems.append(f"gives a delivery time we have no data for: '{s}'")
        # about one order, so a general policy answer can still explain what the warranty covers
        if ("warranty" in s.lower() and outcome != "policy_answer" and not facts.get("warranty_applies")
                and not _NEGATION.search(s)):
            problems.append(f"suggests a warranty that doesn't apply: '{s}'")
    if _INTERNAL.search(reply):
        problems.append("mentions internal-only rules")
    if _CONTACT_CLAIM.search(reply) and not facts.get("contact_preference"):
        problems.append("talks about how we'll contact them or a saved preference, but they never gave one")
    if outcome in NOTHING_REFUNDED and not on_record and _REFUND_TIMING.search(reply):
        problems.append("talks about refund timing, but nothing is being refunded")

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
    if (outcome in ("auto_refund", "refund_after_approval") or on_record and outcome == "info_only") and "5-7" not in reply:
        problems.append("must say the money arrives in 5-7 business days")
    if facts.get("missing") == "photo" and "photo" not in reply.lower():
        problems.append("must ask for a photo of the damage")
    if facts.get("missing") == "order_id":
        if "order" not in reply.lower():
            problems.append("must ask for the order number")
        # the whole point of looking them up is so the customer can just pick one
        unlisted = [str(o["order_id"]) for o in facts.get("your_orders", []) if str(o["order_id"]) not in reply]
        if unlisted:
            problems.append(f"must list the customer's orders, missing {', '.join(unlisted)}")
        if facts.get("reason") == "unknown" and not _ASKS_WHAT_HAPPENED.search(reply):
            problems.append("must ask what went wrong with the order")
    return CheckResult(ok=not problems, problems=problems)
