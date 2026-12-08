"""Command line front door. Handy for demos and for poking at the graph without the UI.

    python -m app.cli ask C002 "my blender from order 4471 arrived cracked" --photo
    python -m app.cli queue
    python -m app.cli approve T-1a2b3c4d5e --as lead-anita
    python -m app.cli reject T-1a2b3c4d5e --as lead-anita --note "the photo shows wear, not transit damage"
    python -m app.cli reset
"""
import argparse
import json
import sys

from app import tickets
from app.service import open_app


def show(view: dict) -> None:
    print(f"ticket {view['ticket_id']}  status={view['status']}  outcome={view['outcome']}")
    if view["approval_request"]:
        req = view["approval_request"]
        print(f"waiting for a lead: refund Rs {req['amount_inr']} on order {req['order_id']} ({req['reason']})")
    if view["reply"]:
        print(f"\nreply: {view['reply']}")
        print(f"cites: {', '.join(view['citations'])}")
    if view.get("lead_note"):
        print(f"lead's note: {view['lead_note']}")


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m app.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="open a ticket as a customer")
    ask.add_argument("customer_id")
    ask.add_argument("message")
    ask.add_argument("--photo", action="store_true", help="attach a photo of the damage")
    sub.add_parser("queue", help="tickets waiting for a lead")
    for name in ("approve", "reject"):
        p = sub.add_parser(name, help=f"{name} a paused refund")
        p.add_argument("ticket_id")
        p.add_argument("--as", dest="lead", required=True, help="the lead's id")
        p.add_argument("--note", default=None, help="why, the customer sees it")
    sub.add_parser("reset", help="wipe and reseed the demo data")
    args = ap.parse_args()

    app = open_app(reset=args.cmd == "reset")
    if args.cmd == "reset":
        print("demo data reset")
    elif args.cmd == "ask":
        show(tickets.start_ticket(app.graph, app.conn, args.customer_id, args.message,
                                  ["photo.jpg"] if args.photo else []))
    elif args.cmd == "queue":
        pending = tickets.pending_approvals(app.graph, app.conn)
        print(json.dumps([{"ticket_id": t["ticket_id"], **t["approval_request"]} for t in pending], indent=2))
    else:
        try:
            show(tickets.decide(app.graph, app.conn, args.ticket_id, args.cmd, args.lead, note=args.note))
        except tickets.NotAwaitingApproval:
            print(f"ticket {args.ticket_id} isn't waiting for approval")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
