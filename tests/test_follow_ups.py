"""short replies that only make sense next to what we said last: no, why?, the air fryer, that's not fair"""
import pytest

from app import graph as graph_mod
from app.agents import intake as intake_mod
from app.agents import messaging as messaging_mod
from app.agents.checker import check_reply
from app.agents.intake import Case
from app.agents.messaging import Reply
from app.tickets import start_ticket
from tests.test_conversation import case, run, state  # noqa: F401  (run is a fixture)

DENIED = "I changed my mind about order 4481, refund please"


def follow_up(kind="refund", reason="unknown", order_id=None) -> Case:
    return Case(request_type=kind, reason=reason, order_id=order_id, requested_amount_inr=None,
                says_photo_attached=False, follows_up=True)


@pytest.mark.parametrize("text", ["no", "No.", "nope", "no thanks", "No, thank you!", "that's all", "that’s it",
                                  "nothing else", "i'm good", "all good", "bye", "ok bye", "ok", "Okay.", "got it",
                                  "nahi", "nahin", "bas", "kuch nahi", "theek hai", "thik hai", "👍", "ok thank you"])
def test_a_plain_no_or_goodbye_is_spotted_by_code(text):
    assert intake_mod.is_closing(text)


@pytest.mark.parametrize("text", ["no, my kettle is still broken", "no I want a refund for 4471",
                                  "nothing works on my blender", "not good, my order is late", "hello", "why?",
                                  "ok but when will I get my money", "thanks"])
def test_a_no_with_a_request_in_it_still_goes_to_the_model(text):
    assert not intake_mod.is_closing(text)


def test_a_bare_no_closes_the_chat_without_asking_a_model(conn, run):
    # "no" used to come back as off topic with the same "anything else?" offer. no model sees it now
    g, seen = run({}, reply="No problem, have a lovely day!")
    view = start_ticket(g, conn, "C001", "no", [], ticket_id="T1", trace_dir=None)
    s = state(g, "T1")
    assert seen == [] and s["intake_by"] == "code"
    assert view["outcome"] == "goodbye" and s["tool_log"] == []
    assert any(step["who"] == "code" and step["what"] == "Read the request" for step in view["steps"])


def test_no_still_answers_an_open_question(conn, run):
    # after "which order?" a "no" belongs to that question, so it gets joined to it like any other answer
    g, seen = run({"i want refund": case(), "i want refund\nno": case()},
                  reply="Which order is this about? Your orders are 4473 and 4475. What went wrong?")
    start_ticket(g, conn, "C003", "i want refund", [], ticket_id="T1", trace_dir=None)
    start_ticket(g, conn, "C003", "no", [], ticket_id="T2", trace_dir=None)
    assert seen == ["i want refund", "i want refund\nno"]


def test_naming_the_product_answers_which_order(conn, run):
    # "the air fryer" used to get "which order?" all over again. they only have one air fryer
    g, _ = run({"i want refund": case(), "i want refund\nthe air fryer": case()},
               reply="Which order is this about? Your orders are 4473 and 4475. What went wrong?")
    start_ticket(g, conn, "C003", "i want refund", [], ticket_id="T1", trace_dir=None)
    view = start_ticket(g, conn, "C003", "the air fryer", [], ticket_id="T2", trace_dir=None)
    assert state(g, "T2")["case"]["order_id"] == 4473 and view["outcome"] == "deny_window"
    assert any(step["what"] == "Linked the order" for step in view["steps"])


def test_a_product_two_orders_share_is_still_asked_about(conn, run):
    # C004 has two air fryers, so "the air fryer" can't pick one
    g, _ = run({"i want refund": case(), "i want refund\nthe air fryer": case()},
               reply="Which order is this about? Your orders are 4477 and 4478. What went wrong?")
    start_ticket(g, conn, "C004", "i want refund", [], ticket_id="T1", trace_dir=None)
    view = start_ticket(g, conn, "C004", "the air fryer", [], ticket_id="T2", trace_dir=None)
    assert view["outcome"] == "ask_for_info"


def test_why_after_a_no_is_about_the_same_order(conn, run, monkeypatch):
    # "why?" right after a refund was turned down came back as off topic. now it carries the order and reason
    g, _ = run({DENIED: case(reason="change_of_mind", order_id=4481)},
               reply="That order is past the 30 day window, so it can't be refunded.")
    first = start_ticket(g, conn, "C001", DENIED, [], ticket_id="T1", trace_dir=None)
    assert first["outcome"] == "deny_window"

    shown = []

    def intake(message, previous=None):
        shown.append(previous)
        return follow_up()
    monkeypatch.setattr(graph_mod, "run_intake", intake)
    view = start_ticket(g, conn, "C001", "why?", [], ticket_id="T2", trace_dir=None)
    # the model got our own record of the last reply, never the reply text itself
    assert shown == [{"outcome": "deny_window", "order_id": 4481, "order_outcome": "deny_window",
                      "reason": "change_of_mind"}]
    s = state(g, "T2")
    assert s["case"]["order_id"] == 4481 and s["case"]["reason"] == "change_of_mind"
    assert view["outcome"] == "deny_window"


def test_a_new_request_doesnt_get_the_last_order(conn, run, monkeypatch):
    g, _ = run({DENIED: case(reason="change_of_mind", order_id=4481)}, reply="Which order is this about?")
    start_ticket(g, conn, "C001", DENIED, [], ticket_id="T1", trace_dir=None)
    # the model says it's not a follow up, so nothing is carried over
    monkeypatch.setattr(graph_mod, "run_intake", lambda message, previous=None: case(kind="order_help"))
    view = start_ticket(g, conn, "C001", "I need help with an order", [], ticket_id="T2", trace_dir=None)
    assert state(g, "T2")["case"]["order_id"] is None and view["outcome"] == "ask_for_info"


def test_my_other_order_isnt_the_one_we_just_talked_about(conn, run, monkeypatch):
    g, _ = run({DENIED: case(reason="change_of_mind", order_id=4481)}, reply="Which order is this about?")
    start_ticket(g, conn, "C001", DENIED, [], ticket_id="T1", trace_dir=None)
    monkeypatch.setattr(graph_mod, "run_intake", lambda message, previous=None: follow_up(kind="order_help"))
    start_ticket(g, conn, "C001", "what about my other order?", [], ticket_id="T2", trace_dir=None)
    assert state(g, "T2")["previous"]["order_id"] == 4481 and state(g, "T2")["case"]["order_id"] is None


def test_unhappy_after_a_no_goes_to_a_person(conn, run, monkeypatch):
    g, _ = run({DENIED: case(reason="change_of_mind", order_id=4481)},
               reply="Sorry about that. A member of the team will look at this and get back to you.")
    start_ticket(g, conn, "C001", DENIED, [], ticket_id="T1", trace_dir=None)
    monkeypatch.setattr(graph_mod, "run_intake", lambda message, previous=None: follow_up(kind="needs_person"))
    view = start_ticket(g, conn, "C001", "that's not fair, this is useless", [], ticket_id="T2", trace_dir=None)
    assert view["outcome"] == "escalate"


def test_why_read_as_a_status_question_still_explains_the_no(conn, run, monkeypatch):
    # the model called "why?" a status question, and the reply just said there's no refund, not why
    g, _ = run({DENIED: case(reason="change_of_mind", order_id=4481)},
               reply="That order is past the 30 day window, so it can't be refunded.")
    start_ticket(g, conn, "C001", DENIED, [], ticket_id="T1", trace_dir=None)
    monkeypatch.setattr(graph_mod, "run_intake", lambda message, previous=None: follow_up(kind="refund_status"))
    view = start_ticket(g, conn, "C001", "why?", [], ticket_id="T2", trace_dir=None)
    assert view["outcome"] == "deny_window"
    # "when will I get my money?" is a real status question though, it stays one
    view = start_ticket(g, conn, "C001", "when will I get my money?", [], ticket_id="T3", trace_dir=None)
    assert view["outcome"] == "info_only"


def test_but_why_keeps_the_reason_even_when_the_model_fills_the_order(conn, run, monkeypatch):
    # the model put 4477 in itself, so the reason never came across and it asked "why are you returning it?"
    sale = "I changed my mind about the air fryer from order 4477, please refund it."
    g, _ = run({sale: case(reason="change_of_mind", order_id=4477)}, reply="Sale items are final sale.")
    assert start_ticket(g, conn, "C004", sale, [], ticket_id="T1", trace_dir=None)["outcome"] == "deny_final_sale"
    monkeypatch.setattr(graph_mod, "run_intake", lambda message, previous=None: follow_up(order_id=4477))
    view = start_ticket(g, conn, "C004", "but why?", [], ticket_id="T2", trace_dir=None)
    assert state(g, "T2")["case"]["reason"] == "change_of_mind" and view["outcome"] == "deny_final_sale"


def test_a_thanks_in_between_doesnt_lose_the_order(conn, run, monkeypatch):
    g, _ = run({DENIED: case(reason="change_of_mind", order_id=4481), "thanks": case(kind="greeting")},
               reply="You're welcome!")
    start_ticket(g, conn, "C001", DENIED, [], ticket_id="T1", trace_dir=None)
    start_ticket(g, conn, "C001", "thanks", [], ticket_id="T2", trace_dir=None)
    monkeypatch.setattr(graph_mod, "run_intake", lambda message, previous=None: follow_up(kind="refund_status"))
    start_ticket(g, conn, "C001", "when will I get the money?", [], ticket_id="T3", trace_dir=None)
    s = state(g, "T3")
    assert s["previous"]["outcome"] == "greeting" and s["previous"]["order_id"] == 4481
    assert s["case"]["order_id"] == 4481


def test_follow_up_rules_only_go_out_with_context(monkeypatch):
    # in the main prompt they turned a fresh "how long do refunds take?" into a status question
    sent = []
    monkeypatch.setattr(intake_mod, "structured", lambda schema, messages, instructions, model:
                        sent.append((instructions, [m.content for m in messages])) or case(kind="policy_question"))
    monkeypatch.setattr(intake_mod, "get_model", lambda name: None)
    intake_mod.run_intake("how long do refunds take?")
    intake_mod.run_intake("why?", {"outcome": "deny_window", "order_id": 4481, "order_outcome": "deny_window"})
    (rules, fresh), (_, follow) = sent
    assert "follows_up true" not in rules and len(fresh) == 1
    assert len(follow) == 2 and "follows_up true" in follow[0] and "order we last talked about is 4481" in follow[0]


def test_the_first_message_has_no_context(conn, run, monkeypatch):
    shown = []
    g, _ = run({}, reply="Hello! How can I help?")
    monkeypatch.setattr(graph_mod, "run_intake", lambda message, previous=None: shown.append(previous) or case("greeting"))
    start_ticket(g, conn, "C001", "hello", [], ticket_id="T1", trace_dir=None)
    assert shown == [{}]


def test_the_context_line_is_ours_and_says_what_happened():
    line = intake_mod.earlier_context({"outcome": "goodbye", "order_id": 4481, "order_outcome": "deny_window",
                                       "reason": "change_of_mind"})
    assert "not from the customer" in line and "we said goodbye" in line
    assert "order we last talked about is 4481" in line and "30 day window" in line


def test_a_money_question_isnt_asked_what_went_wrong(conn, run):
    # "when will I get the money?" with no order got asked what went wrong. nothing did
    g, _ = run({"when will I get the money?": case(kind="refund_status")},
               reply="Which order is this about? Your orders are 4472, 4474 and 4481.")
    start_ticket(g, conn, "C001", "when will I get the money?", [], ticket_id="T1", trace_dir=None)
    facts = state(g, "T1")["facts"]
    assert "reason" not in facts
    assert check_reply("Which order is this about? Your orders are 4472, 4474 and 4481.", [], "ask_for_info",
                       facts, set(), conn, "C001", "T1").ok


@pytest.mark.parametrize("reply", ["We've noted your preference for updates. Have a great day!",
                                   "We'll keep you updated via email. Have a great day!",
                                   "The team will reach you by phone."])
def test_no_made_up_contact_promises(conn, reply):
    # memory was empty and a small model still said both of the first two
    assert not check_reply(reply, [], "greeting", {}, set(), conn, "C001", "T1").ok
    # with a saved preference, saying how the team will reach them is fine
    assert check_reply(reply, [], "escalate", {"contact_preference": "email"}, set(), conn, "C001", "T1").ok


def test_a_no_doesnt_talk_about_refund_timing(conn):
    reply = "Your item is final sale for change-of-mind returns. Refunds are processed within 5-7 business days."
    result = check_reply(reply, [], "deny_final_sale", {}, set(), conn, "C004", "T1")
    assert not result.ok and any("timing" in p for p in result.problems)
    assert check_reply("Your item is final sale for change-of-mind returns.", [], "deny_final_sale", {}, set(),
                       conn, "C004", "T1").ok


def test_the_reply_writer_only_hears_about_preferences_when_there_is_one(monkeypatch):
    sent = []
    monkeypatch.setattr(messaging_mod, "structured",
                        lambda schema, messages, instructions, model: sent.append((instructions, messages[0].content))
                        or Reply(message="ok", citations=[]))
    monkeypatch.setattr(messaging_mod, "get_model", lambda name: None)
    messaging_mod.run_messaging("greeting", {}, [], "nahi")
    messaging_mod.run_messaging("greeting", {"contact_preference": "email", "contact_preference_new": True}, [],
                                "email me please")
    (rules, plain), (_, noted) = sent
    assert "contact_preference" not in rules and "prefer" not in plain
    assert "prefer email for updates" in noted
