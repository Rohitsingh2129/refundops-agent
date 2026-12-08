"""Follow-ups, the "which order?" question, honest status answers and the step trace.

Started from a real bad chat on the demo: "i want refund", then "4473" on its own became a status
question and the reply said the refund "will be processed shortly" when nothing was refunded.
"""
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app import graph as graph_mod
from app.agents.checker import check_reply
from app.agents.intake import Case
from app.agents.messaging import Reply
from app.graph import Deps, build_graph
from app.kg.build import build_graph as build_kg
from app.rag.retrieve import get_retriever
from app.services.payments import PaymentGateway
from app.templates import fallback_reply
from app.tickets import latest_conversation, start_ticket
from tests.fakes import ScriptedModel, full_run


def case(kind="refund", reason="unknown", order_id=None) -> Case:
    return Case(request_type=kind, reason=reason, order_id=order_id, requested_amount_inr=None,
                says_photo_attached=False)


@pytest.fixture
def run(conn, monkeypatch):
    """Graph whose intake answers from a dict of message -> Case, and records what it was shown."""
    seen = []

    def setup(cases: dict[str, Case], reply="Thanks, we're looking into it.", agent=()):
        def intake(message):
            seen.append(message)
            return cases[message]
        monkeypatch.setattr(graph_mod, "run_intake", intake)
        monkeypatch.setattr(graph_mod, "run_messaging",
                            lambda outcome, facts, chunks, message, feedback=None: Reply(message=reply, citations=[]))
        deps = Deps(conn=conn, gateway=PaymentGateway(conn), retriever=get_retriever(), kg=build_kg(conn),
                    model=ScriptedModel(list(agent)))
        g = build_graph(deps, InMemorySaver())
        return g, seen
    return setup


def state(g, ticket_id):
    return g.get_state({"configurable": {"thread_id": ticket_id}}).values


def test_the_answer_to_a_question_is_read_with_the_original_request(conn, run):
    g, seen = run({"i want refund": case(), "i want refund\n4473": case(order_id=4473)},
                  reply="Which order is this about? Your orders are 4473 and 4475. What went wrong?")
    first = start_ticket(g, conn, "C003", "i want refund", [], ticket_id="T1", trace_dir=None)
    assert first["outcome"] == "ask_for_info"
    # the question comes with this customer's own orders to pick from, nobody else's
    facts = state(g, "T1")["facts"]
    assert {o["order_id"] for o in facts["your_orders"]} == {4473, 4475}
    assert facts["reason"] == "unknown"

    second = start_ticket(g, conn, "C003", "4473", [], ticket_id="T2", trace_dir=None)
    assert seen[-1] == "i want refund\n4473"
    assert second["follow_up_of"] == "T1"
    # read as a refund request, so the 40 day old order is denied, not answered as a status question
    assert second["outcome"] == "deny_window"


def test_photos_from_the_first_message_carry_over(conn, run):
    g, _ = run({"blender jar cracked": case(reason="damaged"),
                "blender jar cracked\n4471": case(reason="damaged", order_id=4471)},
               agent=full_run(4471, 6499))
    start_ticket(g, conn, "C002", "blender jar cracked", ["photo-1.jpg"], ticket_id="T1", trace_dir=None)
    view = start_ticket(g, conn, "C002", "4471", [], ticket_id="T2", trace_dir=None)
    assert state(g, "T2")["attachments"] == ["photo-1.jpg"]
    # with the photo, the damaged blender is eligible and goes to a lead, instead of asking for a photo again
    assert view["status"] == "awaiting_approval"


def test_only_an_open_question_joins_messages(conn, run):
    g, seen = run({"refund 4473 please": case(order_id=4473), "and 4475?": case(kind="refund_status", order_id=4475)})
    assert start_ticket(g, conn, "C003", "refund 4473 please", [], ticket_id="T1", trace_dir=None)["outcome"] == "deny_window"
    view = start_ticket(g, conn, "C003", "and 4475?", [], ticket_id="T2", trace_dir=None)
    assert seen[-1] == "and 4475?" and view["follow_up_of"] is None
    # still one conversation for the customer though, so one reference number
    assert view["conversation_id"] == "T1"


def test_a_new_conversation_starts_after_a_break_and_per_customer(conn, run):
    g, _ = run({"refund 4473 please": case(order_id=4473), "refund 4472 please": case(order_id=4472)})
    start_ticket(g, conn, "C003", "refund 4473 please", [], ticket_id="T1", trace_dir=None)
    other = start_ticket(g, conn, "C001", "refund 4472 please", [], ticket_id="T2", trace_dir=None)
    assert other["conversation_id"] == "T2"
    conn.execute("UPDATE tickets SET created_at = datetime('now', '-2 hours') WHERE ticket_id = 'T1'")
    later = start_ticket(g, conn, "C003", "refund 4473 please", [], ticket_id="T3", trace_dir=None)
    assert later["conversation_id"] == "T3"


def test_another_customer_never_picks_up_the_question(conn, run):
    g, seen = run({"i want refund": case(), "4471": case(order_id=4471)})
    start_ticket(g, conn, "C003", "i want refund", [], ticket_id="T1", trace_dir=None)
    view = start_ticket(g, conn, "C002", "4471", [], ticket_id="T2", trace_dir=None)
    assert seen[-1] == "4471" and view["follow_up_of"] is None


def test_status_with_no_refund_cannot_promise_one(conn, run):
    # the exact reply from the demo. both drafts fail the checker, so the honest template goes out
    g, _ = run({"4473": case(kind="order_help", order_id=4473)},
               reply="Your refund for order 4473 will be processed shortly.")
    view = start_ticket(g, conn, "C003", "4473", [], ticket_id="T1", trace_dir=None)
    s = state(g, "T1")
    assert view["outcome"] == "info_only" and s["facts"]["refunds"] == []
    assert s["reply_source"] == "template"
    assert "no refund on order 4473 yet" in s["reply"]


def test_checker_on_promises(conn):
    def problems(reply, outcome="ask_for_info", facts=None):
        return check_reply(reply, [], outcome, facts or {}, set(), conn, "C003", "T-x").problems

    assert problems("Your refund will be processed once you share the order number.")
    assert problems("We will process your refund shortly.")
    assert not problems("No refund will be processed for this order.")
    # a status answer can talk about a refund an earlier ticket made, and has to say when the money lands
    refunded = {"refunds": [{"amount_inr": 1499}]}
    assert not problems("Your refund of Rs 1,499 is on its way and arrives in 5-7 business days.", "info_only", refunded)
    assert problems("Your refund of Rs 1,499 is on its way.", "info_only", refunded)
    # with no refund on record, no 5-7 days line is needed
    assert not problems("There's no refund on order 4473 yet.", "info_only", {"refunds": []})


def test_asking_which_order_has_to_list_them_and_ask_what_happened(conn):
    facts = {"missing": "order_id", "reason": "unknown",
             "your_orders": [{"order_id": 4471, "product": "BlendPro Power Blender"},
                             {"order_id": 4476, "product": "HomeNest Electric Kettle"}]}

    def problems(reply, **extra):
        return check_reply(reply, [], "ask_for_info", {**facts, **extra}, set(), conn, "C002", "T-x").problems

    # what qwen3 actually wrote for "i want refund": fine on the orders, never asked what went wrong
    lazy = ("We need your order number to process your request. You have two orders: 4471 (BlendPro Power Blender) "
            "and 4476 (HomeNest Electric Kettle). Please specify which one you want a refund for.")
    assert problems(lazy) == ["must ask what went wrong with the order"]
    assert not problems(lazy, reason="damaged")
    assert problems("Which order is it, 4471? And what went wrong?") == ["must list the customer's orders, missing 4476"]
    assert not problems("Which order is this about, 4471 or 4476? And what happened with it?")
    assert not problems(fallback_reply("ask_for_info", facts))


def test_steps_show_who_did_what(conn, run):
    g, _ = run({"i want refund": case(), "blender 4471 cracked": case(reason="damaged", order_id=4471)},
               agent=full_run(4471, 6499))
    asked = start_ticket(g, conn, "C002", "i want refund", [], ticket_id="T1", trace_dir=None)
    whats = [s["what"] for s in asked["steps"]]
    assert whats[:3] == ["Checked the message", "Read the request", "Picked the route"]
    assert "Listed the customer's orders" in whats and whats[-1] == "Wrote the reply"

    conn.execute("UPDATE tickets SET created_at = datetime('now', '-2 hours')")  # old question, not a follow-up
    paused = start_ticket(g, conn, "C002", "blender 4471 cracked", ["photo-1.jpg"], ticket_id="T2", trace_dir=None)
    steps = paused["steps"]
    assert [s["who"] for s in steps if s["what"] == "Searched the policies"] == ["agent"]
    assert steps[-1]["what"] == "Paused for approval" and steps[-1]["who"] == "lead"
    lookup = next(s for s in steps if s["what"] == "Looked up order 4471")
    assert lookup["who"] == "code" and "eligible" in lookup["detail"]


def test_a_sentence_in_citations_is_dropped_but_a_made_up_id_still_fails(conn, run, monkeypatch):
    # qwen3 on golden case G07 pasted a policy sentence where the chunk id goes, twice, and got the template
    g, _ = run({"kettle 4472 arrived broken": case(reason="damaged", order_id=4472),
                "kettle 4480 arrived broken": case(reason="damaged", order_id=4480)})

    def reply_with(citations):
        monkeypatch.setattr(graph_mod, "run_messaging", lambda *a, **kw: Reply(
            message="Sorry about the kettle. Could you send a photo of the damage for order 4472?", citations=citations))

    reply_with(["A photo of the damage is needed before a damage refund can be issued."])
    ok = start_ticket(g, conn, "C001", "kettle 4472 arrived broken", [], ticket_id="T1", trace_dir=None)
    assert ok["outcome"] == "ask_for_info" and state(g, "T1")["reply_source"] != "template"
    assert "Sorry about the kettle" in ok["reply"]

    # another customer, or this would join T1 as the answer to its question
    reply_with(["refund-policy:v9:made-up-section"])
    start_ticket(g, conn, "C005", "kettle 4480 arrived broken", [], ticket_id="T2", trace_dir=None)
    assert state(g, "T2")["reply_source"] == "template"
    assert state(g, "T2")["check"]["problems"] == ["cites refund-policy:v9:made-up-section, which was never retrieved for this ticket"]


def test_the_reply_writer_is_told_what_the_checker_will_demand(monkeypatch):
    from app.agents import messaging
    seen = []
    monkeypatch.setattr(messaging, "get_model", lambda name: None)
    monkeypatch.setattr(messaging, "structured", lambda schema, msgs, *a: seen.append(msgs[0].content) or Reply(message="ok", citations=[]))
    facts = {"missing": "order_id", "reason": "unknown",
             "your_orders": [{"order_id": 4471, "product": "BlendPro Power Blender"}]}
    messaging.run_messaging("ask_for_info", facts, [], "i want refund", feedback="must ask what went wrong with the order")
    must = next(line for line in seen[0].splitlines() if line.startswith("MUST:"))
    assert "4471 (BlendPro Power Blender)" in must and "Ask what went wrong" in must
    assert "still does everything under MUST" in seen[0]


def test_signing_back_in_gets_the_latest_conversation_in_its_own_words(conn, run):
    g, _ = run({"i want refund": case(), "i want refund\n4473, call me on [PHONE]": case(order_id=4473),
                "refund 4472 please": case(order_id=4472)},
               reply="Which order is this about? Your orders are 4473 and 4475. What went wrong?")
    start_ticket(g, conn, "C003", "i want refund", [], ticket_id="T1", trace_dir=None)
    conn.execute("UPDATE tickets SET created_at = datetime('now', '-2 hours') WHERE ticket_id = 'T1'")
    start_ticket(g, conn, "C003", "i want refund", [], ticket_id="T2", trace_dir=None)
    start_ticket(g, conn, "C001", "refund 4472 please", [], ticket_id="T3", trace_dir=None)
    start_ticket(g, conn, "C003", "4473, call me on 98765 43210", [], ticket_id="T4", trace_dir=None)

    back = latest_conversation(g, conn, "C003")
    # the old conversation stays out, and so does the other customer
    assert [t["ticket_id"] for t in back] == ["T2", "T4"]
    # each message as they wrote it, not the joined text the agent read, and still masked
    assert [t["customer_text"] for t in back] == ["i want refund", "4473, call me on [PHONE]"]
    assert [t["ticket_id"] for t in latest_conversation(g, conn, "C001")] == ["T3"]
    assert latest_conversation(g, conn, "C006") == []
