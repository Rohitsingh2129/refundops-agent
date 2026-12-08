"""Graph tests with a scripted fake model, so they run in CI with no LLM.

They pin down the control flow: the approval pause, approve and reject, the stop check, and that a
paused graph resumed twice still pays once.
"""
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.intake import Case
from app.graph import Deps, build_graph
from app.kg.build import build_graph as build_kg
from app.rag.retrieve import get_retriever
from app.services.payments import PaymentGateway
from app.tickets import NotAwaitingApproval, decide, get_ticket, pending_approvals, start_ticket
from tests.fakes import ScriptedModel, call, damaged, full_run, stub_language


@pytest.fixture
def make(conn, monkeypatch):
    def setup(agent_replies, case: Case, reply_text: str):
        stub_language(monkeypatch, case, reply_text)
        model = ScriptedModel(agent_replies)
        deps = Deps(conn=conn, gateway=PaymentGateway(conn), retriever=get_retriever(), kg=build_kg(conn), model=model)
        return build_graph(deps, InMemorySaver()), model
    return setup


def refunds(conn, ticket_id):
    return conn.execute("SELECT amount_inr, approved_by FROM refunds WHERE idempotency_key LIKE ?",
                        (ticket_id + ":%",)).fetchall()


APPROVED_TEXT = ("A support lead approved your refund of Rs 6499 and it has been issued. It reaches your original "
                 "payment method in 5-7 business days. BlendPro's warranty also offers a free replacement.")


def test_big_refund_pauses_then_pays_once_after_approval(conn, make):
    g, _ = make(full_run(4471, 6499), damaged(4471), APPROVED_TEXT)
    view = start_ticket(g, conn, "C002", "jar cracked, order 4471", ["photo.jpg"], ticket_id="T1", trace_dir=None)

    assert view["status"] == "awaiting_approval"
    assert view["approval_request"]["amount_inr"] == 6499
    assert refunds(conn, "T1") == []
    assert [t["ticket_id"] for t in pending_approvals(g, conn)] == ["T1"]

    view = decide(g, conn, "T1", "approve", "lead-anita", trace_dir=None)
    assert view["status"] == "closed" and view["outcome"] == "refund_after_approval"
    assert [tuple(r) for r in refunds(conn, "T1")] == [(6499, "lead-anita")]
    # a second click on approve is refused and still pays only once
    with pytest.raises(NotAwaitingApproval):
        decide(g, conn, "T1", "approve", "lead-anita", trace_dir=None)
    assert len(refunds(conn, "T1")) == 1
    # the decision rests on these, so they're cited even though the fake reply cited nothing
    cited_docs = {c.split(":")[0] for c in view["citations"]}
    assert {"refund-policy", "regional-terms-ca", "warranty-blendpro"} <= cited_docs


def test_lead_rejects_and_no_money_moves(conn, make):
    text = "A support lead reviewed your request and could not approve the refund. BlendPro's warranty may still help."
    g, _ = make(full_run(4471, 6499), damaged(4471), text)
    start_ticket(g, conn, "C002", "jar cracked, order 4471", ["photo.jpg"], ticket_id="T2", trace_dir=None)
    view = decide(g, conn, "T2", "reject", "lead-anita", trace_dir=None)
    assert view["outcome"] == "refund_rejected_by_lead"
    assert refunds(conn, "T2") == []


def test_small_refund_runs_without_pause(conn, make):
    text = "Your refund of Rs 1499 has been issued. It reaches your original payment method in 5-7 business days."
    g, _ = make(full_run(4472, 1499), damaged(4472), text)
    view = start_ticket(g, conn, "C001", "lid snapped, order 4472", ["photo.jpg"], ticket_id="T3", trace_dir=None)
    assert view["status"] == "closed" and view["outcome"] == "auto_refund"
    assert [r["amount_inr"] for r in refunds(conn, "T3")] == [1499]


def test_agent_that_goes_quiet_gets_nudged(conn, make):
    # goes silent on its first turn, the stop check tells it what's next and it carries on
    replies = [AIMessage(content=""), call("search_policy", 1, query="damaged"),
               call("issue_refund", 2, order_id=4472, amount_inr=1499)]
    text = "Your refund of Rs 1499 has been issued. It reaches your original payment method in 5-7 business days."
    g, _ = make(replies, damaged(4472), text)
    view = start_ticket(g, conn, "C001", "lid snapped, order 4472", ["photo.jpg"], ticket_id="T4", trace_dir=None)
    assert view["outcome"] == "auto_refund"


def test_agent_that_never_refunds_escalates_to_a_human(conn, make):
    replies = [call("search_policy", 1, query="damaged")]  # then nothing, forever
    g, _ = make(replies, damaged(4472), "A member of our team will look at this and get back to you.")
    view = start_ticket(g, conn, "C001", "lid snapped, order 4472", ["photo.jpg"], ticket_id="T5", trace_dir=None)
    assert view["outcome"] == "escalate"
    assert refunds(conn, "T5") == []


def test_ineligible_order_never_reaches_the_agent(conn, make):
    # 4473 is 40 days old. code looks it up, sees it's not eligible and finishes without the model
    text = "Order 4473 was delivered 40 days ago, which is past the 30 day return window."
    g, model = make(full_run(4473, 3999), damaged(4473), text)
    view = start_ticket(g, conn, "C003", "air fryer broke, order 4473", ["photo.jpg"], ticket_id="T6", trace_dir=None)
    assert view["outcome"] == "deny_window"
    assert model.calls == 0
    assert refunds(conn, "T6") == []
    # the reply still gets the policy behind the denial, fetched by code
    assert any(c.startswith("refund-policy:v4:") for c in view["citations"])


def test_agent_only_gets_the_judgment_tools_and_its_skills(conn, make):
    text = "Your refund of Rs 1499 has been issued. It reaches your original payment method in 5-7 business days."
    g, model = make(full_run(4472, 1499), damaged(4472), text)
    start_ticket(g, conn, "C001", "lid snapped, order 4472", ["photo.jpg"], ticket_id="T9", trace_dir=None)
    # load_skill only hands back text, lookups stay with code
    assert model.offered and all(names == {"load_skill", "search_policy", "issue_refund"} for names in model.offered)
    state = g.get_state({"configurable": {"thread_id": "T9"}}).values
    by = {(e["tool"], e["by"]) for e in state["tool_log"]}
    assert {("lookup_order", "system"), ("get_related_policies", "system"),
            ("search_policy", "agent"), ("issue_refund", "agent")} <= by


def test_checker_blocks_a_lying_reply_and_falls_back(conn, make):
    # the reply claims a refund on a denied order. both drafts fail, the safe template goes out instead
    g, _ = make(full_run(4473, 3999), damaged(4473), "Your refund has been issued, here's a coupon too.")
    start_ticket(g, conn, "C003", "air fryer broke, order 4473", ["photo.jpg"], ticket_id="T7", trace_dir=None)
    state = g.get_state({"configurable": {"thread_id": "T7"}}).values
    assert state["reply_source"] == "template" and state["needs_human"] is True
    assert "coupon" not in state["reply"].lower()
    assert get_ticket(g, conn, "T7")["outcome"] == "deny_window"


def test_other_customers_order_looks_like_it_does_not_exist(conn, make):
    # C001 asks about 4471, which is C002's. same answer as a made up order number
    g, model = make([], damaged(4471), "I couldn't find that order on your account. Could you check the number?")
    view = start_ticket(g, conn, "C001", "refund order 4471", ["photo.jpg"], ticket_id="T8", trace_dir=None)
    assert view["outcome"] == "deny_not_found"
    assert model.calls == 0
