"""The gradio handlers, run against the real in-process backend with a scripted model, so no LLM."""
from pathlib import Path

import gradio as gr
import pytest
from PIL import Image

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


def test_full_approval_flow_with_a_photo(blender, tmp_path):
    history = {}
    upload = photo(tmp_path)
    chat, box, pending = ui.show_pending("C002", {"text": "  my blender from order 4471 arrived cracked  ",
                                                   "files": [upload]}, history)
    assert box == {"text": "", "files": []}
    assert pending["text"] == "my blender from order 4471 arrived cracked"
    assert chat[-1]["metadata"]["status"] == "pending"

    history, chat = ui.send("C002", pending, history)
    user, answer = chat
    assert user["content"][1]["path"].endswith("photo-1.jpg")  # our name, not the uploaded one
    assert "Waiting for a support lead" in answer["content"] and "Rs 6,499" in answer["content"]

    note, rows, pick = ui.load_queue("test-token")
    assert len(rows) == 1 and rows[0][3] == "Rs 6,499" and rows[0][5] == 1
    details, photos = ui.show_review("test-token", pick.value)
    assert "Rs 6,499 refund" in details and "1 photo(s)" in details
    assert [Path(p).name for p in photos] == ["photo-1.jpg"]

    done, *_ = ui.decide("test-token", pick.value, "approve")
    assert "Refunded after approval" in done

    history, chat = ui.check_again("C002", history)
    assert "Refunded after approval" in chat[1]["content"]
    assert "5-7 business days" in chat[1]["content"]
    assert chat[2]["metadata"]["title"] == "Policy sections cited"


def test_only_real_images_get_through(blender, tmp_path):
    fake = tmp_path / "damage.jpg"
    fake.write_text("not a picture")
    with pytest.raises(gr.Error):
        ui.show_pending("C002", {"text": "cracked jar, order 4471", "files": [str(fake)]}, {})
    with pytest.raises(gr.Error):
        ui.show_pending("C002", {"text": "cracked", "files": [photo(tmp_path, f"p{i}.png", "PNG") for i in range(6)]}, {})
    with pytest.raises(gr.Error):
        ui.show_pending("C002", {"text": "   ", "files": [photo(tmp_path)]}, {})
    with pytest.raises(ValueError):
        ui.ticket_folder("../../etc")


def test_lead_side_needs_a_good_token(blender):
    assert "Enter your lead token" in ui.load_queue("")[0]
    assert "isn't valid" in ui.load_queue("wrong")[0]
    assert ui.show_review("wrong", "T-0123456789") == ("", [])
    with pytest.raises(gr.Error):
        ui.decide("test-token", None, "approve")
    with pytest.raises(gr.Error):
        ui.reset("wrong")


def test_model_failure_shows_a_message_not_a_crash(blender, monkeypatch):
    def boom(*_):
        raise RuntimeError("rate limit")
    monkeypatch.setattr(blender, "create", boom)
    history, chat = ui.send("C002", {"text": "order 4471 cracked", "photos": []}, {})
    assert chat[-1]["content"] == ui.NOT_SENT


def test_reset_clears_chats_photos_and_gone_tickets_say_so(blender, tmp_path):
    _, _, pending = ui.show_pending("C002", {"text": "order 4471 cracked", "files": [photo(tmp_path)]}, {})
    history, _ = ui.send("C002", pending, {})
    blender.reset("test-token")
    history, chat = ui.check_again("C002", history)
    assert "demo data was reset" in chat[-1]["content"]

    note, history, chat, *_ = ui.reset("test-token")
    assert history == {} and chat == []
    assert not ui.PHOTO_DIR.exists()


def test_switching_customer_keeps_each_chat(blender):
    history, _ = ui.send("C002", {"text": "order 4471 cracked", "photos": []}, {})
    chat, card = ui.switch_customer("C001", history)
    assert chat == [] and "**4472**" in card
    chat, card = ui.switch_customer("C002", history)
    assert len(chat) >= 2 and "Blender" in card
    assert "4471" in ui.use_sample("C002")["text"]


def test_ui_builds(blender):
    assert isinstance(ui.build_ui(), gr.Blocks)
