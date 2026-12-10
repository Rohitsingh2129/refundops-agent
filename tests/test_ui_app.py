"""gradio handlers against the real in process backend with a scripted model"""
from pathlib import Path

import gradio as gr
import pytest
from PIL import Image

from app import config
from tests.test_ui_backend import backend_for  # noqa: F401  (fixture)
from ui import app as ui

REPLY = ("A support lead approved your refund of Rs 6499 and it has been issued. It reaches your original "
         "payment method in 5-7 business days. BlendPro's warranty also offers a free replacement.")


@pytest.fixture
def blender(backend_for, monkeypatch, tmp_path):  # noqa: F811
    b = backend_for(4471, 6499, REPLY)
    monkeypatch.setattr(ui, "backend", lambda: b)
    monkeypatch.setattr(ui, "PHOTO_DIR", tmp_path / "photos")
    return b


def photo(tmp_path: Path, name: str = "IMG_2041.jpeg", fmt: str = "JPEG") -> str:
    path = tmp_path / name
    Image.new("RGB", (40, 30), "gray").save(path, fmt)
    return str(path)


def signed_in(role: str, user_id: str, password: str) -> dict:
    session, note, *_ = ui.sign_in(role, user_id, password)
    assert session is not None, note
    return session


def test_sign_in_checks_the_password_and_role(blender):
    emily = signed_in(ui.CUSTOMER, " c002 ", config.CUSTOMER_PASSWORD)
    assert emily == {"role": "customer", "id": "C002", "name": "Emily Tremblay", "region": "CA"}
    lead = signed_in(ui.STAFF, "lead-test", "test-token")
    assert lead == {"role": "staff", "id": "lead-test", "token": "test-token"}

    for role, user, pw in [(ui.CUSTOMER, "C002", "wrong"), (ui.CUSTOMER, "C999", config.CUSTOMER_PASSWORD),
                           (ui.CUSTOMER, "C002", "test-token"), (ui.STAFF, "lead-test", config.CUSTOMER_PASSWORD),
                           (ui.STAFF, "lead-someone-else", "test-token"), (ui.STAFF, "lead-test", "pässword"),
                           (ui.CUSTOMER, "", "")]:
        session, note, *_ = ui.sign_in(role, user, pw)
        assert session is None and note, (role, user, pw)


def test_demo_accounts_fill_in_only_demo_passwords(blender, monkeypatch):
    assert ui.fill_account(ui.CUSTOMER, "C001") == ("C001", config.CUSTOMER_PASSWORD)
    monkeypatch.setattr(ui, "DEMO_LEAD_ID", "")
    assert ui.demo_accounts(ui.STAFF) == []  # no demo token, no staff demo account
    monkeypatch.setattr(ui, "DEMO_LEAD_ID", "lead-test")
    monkeypatch.setattr(ui, "DEMO_LEAD_TOKEN", "test-token")
    assert ui.demo_accounts(ui.STAFF) == [("Support lead (lead-test)", "lead-test")]
    assert ui.fill_account(ui.STAFF, "lead-test") == ("lead-test", "test-token")
    assert ui.fill_account(ui.STAFF, "lead-boss") == (gr.skip(), gr.skip())
    assert len(ui.demo_accounts(ui.CUSTOMER)) == 6


def test_handlers_need_the_right_session(blender):
    emily = signed_in(ui.CUSTOMER, "C002", config.CUSTOMER_PASSWORD)
    with pytest.raises(gr.Error):
        ui.show_pending(None, {"text": "order 4471 cracked", "files": []}, [])
    assert ui.load_queue(emily)[:2] == ("", [])
    assert ui.show_review(emily, "T-0123456789") == ("Pick a ticket to review it here.", [])
    with pytest.raises(gr.Error):
        ui.decide(emily, "T-0123456789", "approve")
    with pytest.raises(gr.Error):
        ui.reset(emily)
    assert ui.decide(signed_in(ui.STAFF, "lead-test", "test-token"), None, "approve")[0] == "**Pick a ticket first.**"


def test_full_approval_flow_with_a_photo(blender, tmp_path):
    emily = signed_in(ui.CUSTOMER, "C002", config.CUSTOMER_PASSWORD)
    lead = signed_in(ui.STAFF, "lead-test", "test-token")
    upload = photo(tmp_path)
    chat, box, pending = ui.show_pending(emily, {"text": "  my blender from order 4471 arrived cracked  ",
                                                 "files": [upload]}, [])
    assert box == {"text": "", "files": []}
    assert pending["text"] == "my blender from order 4471 arrived cracked"
    assert chat[-1]["metadata"]["status"] == "pending"

    history, chat = ui.send(emily, pending, [])
    user, steps, answer = chat
    assert user["content"][1]["path"].endswith("photo-1.jpg")  # our name, not the uploaded one
    assert steps["metadata"]["title"] == "How the agent handled this"
    assert "Paused for approval" in steps["content"] and "(refund agent," in steps["content"]
    assert "Waiting for a support lead" in answer["content"] and "Rs 6,499" in answer["content"]
    assert f"Reference {history[0]['ticket']['conversation_id']}" in answer["content"]

    note, rows, pick = ui.load_queue(lead)
    assert len(rows) == 1 and rows[0][3] == "Rs 6,499" and rows[0][5] == 1
    details, photos = ui.show_review(lead, pick.value)
    assert "Rs 6,499 refund" in details and "1 photo(s)" in details and "What the agent did" in details
    assert [Path(p).name for p in photos] == ["photo-1.jpg"]

    done, *_ = ui.decide(lead, pick.value, "approve")
    assert "Refunded after approval" in done

    history, chat = ui.check_again(emily, history)
    assert "Refunded Rs 6,499" in chat[1]["content"] and "after lead-test approved it" in chat[1]["content"]
    assert "Refunded after approval" in chat[2]["content"] and "5-7 business days" in chat[2]["content"]
    assert chat[3]["metadata"]["title"] == "Policy sections cited"


def test_reason_box_only_shows_up_for_a_reject(blender, tmp_path):
    emily = signed_in(ui.CUSTOMER, "C002", config.CUSTOMER_PASSWORD)
    lead = signed_in(ui.STAFF, "lead-test", "test-token")
    _, _, pending = ui.show_pending(emily, {"text": "order 4471 arrived cracked", "files": [photo(tmp_path)]}, [])
    ui.send(emily, pending, [])
    pick = ui.load_queue(lead)[2].value

    assert ui.open_reject(None)[-1] == "**Pick a ticket first.**"
    box, button, _, said = ui.open_reject(pick)
    assert box["visible"] is True and button["visible"] is False and said == ""
    assert ui.close_reject() == (gr.update(visible=False), gr.update(visible=True), "")

    # no reason yet, so the box stays open and nothing is decided
    out = ui.confirm_reject(lead, pick, "  ")
    assert "Add a short note" in out[0] and out[-2]["visible"] is True and out[-1]["visible"] is False
    assert len(ui.load_queue(lead)[1]) == 1

    out = ui.confirm_reject(lead, pick, "The photo shows wear, not shipping damage.")
    assert "Rejected by a support lead" in out[0] and out[1] == ""
    assert out[-2]["visible"] is False and out[-1]["visible"] is True
    assert ui.load_queue(lead)[1] == []


def test_follow_up_ticket_gets_the_earlier_photos(blender, tmp_path):
    first = ui.save_photos("T-aaa", ui.check_photos([photo(tmp_path, "a.png", "PNG")]))
    second = ui.save_photos("T-bbb", ui.check_photos([photo(tmp_path)]), carry_from="T-aaa")
    assert [Path(p).name for p in first] == ["photo-1.png"]
    assert [Path(p).name for p in second] == ["photo-2.jpg"]  # what this message showed
    assert [Path(p).name for p in ui.photos_for("T-bbb")] == ["photo-1.png", "photo-2.jpg"]  # what the lead sees
    # and what the chat shows when it comes back after a sign in
    assert [Path(p).name for p in ui.own_photos({"ticket_id": "T-bbb", "follow_up_of": "T-aaa"})] == ["photo-2.jpg"]


def test_only_real_images_get_through(blender, tmp_path):
    emily = {"role": "customer", "id": "C002"}
    fake = tmp_path / "damage.jpg"
    fake.write_text("not a picture")
    with pytest.raises(gr.Error):
        ui.show_pending(emily, {"text": "cracked jar, order 4471", "files": [str(fake)]}, [])
    with pytest.raises(gr.Error):
        ui.show_pending(emily, {"text": "cracked", "files": [photo(tmp_path, f"p{i}.png", "PNG") for i in range(6)]}, [])
    with pytest.raises(gr.Error):
        ui.show_pending(emily, {"text": "   ", "files": [photo(tmp_path)]}, [])
    with pytest.raises(ValueError):
        ui.ticket_folder("../../etc")


def test_model_failure_shows_a_message_not_a_crash(blender, monkeypatch):
    def boom(*_):
        raise RuntimeError("rate limit")
    monkeypatch.setattr(blender, "create", boom)
    history, chat = ui.send({"role": "customer", "id": "C002"}, {"text": "order 4471 cracked", "photos": []}, [])
    assert chat[-1]["content"] == ui.NOT_SENT


def test_reset_wipes_photos_and_gone_tickets_say_so(blender, tmp_path):
    emily = {"role": "customer", "id": "C002"}
    lead = {"role": "staff", "id": "lead-test", "token": "test-token"}
    _, _, pending = ui.show_pending(emily, {"text": "order 4471 cracked", "files": [photo(tmp_path)]}, [])
    history, _ = ui.send(emily, pending, [])
    note, *_ = ui.reset(lead)
    assert note == "Demo data reset." and not ui.PHOTO_DIR.exists()
    history, chat = ui.check_again(emily, history)
    assert "demo data was reset" in chat[-1]["content"]


def test_signing_out_clears_the_chat(blender):
    emily = signed_in(ui.CUSTOMER, "C002", config.CUSTOMER_PASSWORD)
    history, _ = ui.send(emily, {"text": "order 4471 cracked", "photos": []}, [])
    assert history
    session, note, password, *views = ui.sign_out()
    assert session is None and views[-1] == [] and views[-2] == []
    card = ui.customer_card("C002")
    assert "Order 4471" in card and "Order 4476" in card and "waits for a support lead" in card
    assert "4472" not in card  # someone else's order
    assert "4471" in ui.use_sample(emily)["text"]


def test_every_order_has_a_hint_and_the_diagram_covers_the_graph(blender):
    orders = [o["order_id"] for p in ui.customers() for o in p["orders"]]
    assert len(orders) == 13 and all(ui.SCENARIOS.get(int(o)) for o in orders)
    nodes = set(blender.app.graph.get_graph().nodes) - {"__start__", "__end__"}
    assert nodes and all(name in ui.DIAGRAM for name in nodes)  # the drawing can't drift from the graph


def test_ui_builds(blender):
    assert isinstance(ui.build_ui(), gr.Blocks)


def test_signing_back_in_brings_the_conversation_back(blender, tmp_path):
    emily = signed_in(ui.CUSTOMER, "C002", config.CUSTOMER_PASSWORD)
    lead = signed_in(ui.STAFF, "lead-test", "test-token")
    _, _, pending = ui.show_pending(emily, {"text": "my blender from order 4471 arrived cracked",
                                            "files": [photo(tmp_path)]}, [])
    history, _ = ui.send(emily, pending, [])
    ui.sign_out()
    ui.decide(lead, ui.load_queue(lead)[2].value, "approve")

    *_, chat, history = ui.sign_in(ui.CUSTOMER, "C002", config.CUSTOMER_PASSWORD)
    assert history[0]["message"] == "my blender from order 4471 arrived cracked"
    assert [Path(p).name for p in history[0]["photos"]] == ["photo-1.jpg"]
    assert "Refunded after approval" in chat[2]["content"]  # as it stands now, not as it was
    *_, chat, history = ui.sign_in(ui.CUSTOMER, "C001", config.CUSTOMER_PASSWORD)
    assert history == [] and chat == []  # nobody else sees it

    # a message the agent never finished says so instead of vanishing
    conversation = blender.app.conn.execute("SELECT conversation_id FROM tickets").fetchone()[0]
    blender.app.conn.execute("INSERT INTO tickets (ticket_id, customer_id, status, conversation_id, customer_text) "
                             "VALUES ('T-dead00', 'C002', 'open', ?, 'anyone there?')", (conversation,))
    *_, chat, history = ui.sign_in(ui.CUSTOMER, "C002", config.CUSTOMER_PASSWORD)
    assert history[-1] == {"message": "anyone there?", "photos": [], "error": ui.NOT_FINISHED}
