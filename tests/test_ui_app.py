"""The gradio handlers, run against the real in-process backend with a scripted model, so no LLM."""
import gradio as gr
import pytest

from tests.test_ui_backend import backend_for  # noqa: F401  (fixture)
from ui import app as ui

REPLY = ("A support lead approved your refund of Rs 6499 and it has been issued. It reaches your original "
         "payment method in 5-7 business days. BlendPro's warranty also offers a free replacement.")


@pytest.fixture
def blender(backend_for, monkeypatch):  # noqa: F811
    b = backend_for(4471, 6499, REPLY)
    monkeypatch.setattr(ui, "backend", lambda: b)
    return b


def test_full_approval_flow_through_the_handlers(blender):
    history = {}
    chat, box, pending = ui.show_pending("C002", "  my blender from order 4471 arrived cracked  ", history)
    assert box == "" and pending == "my blender from order 4471 arrived cracked"
    assert chat[-1]["content"] == "Looking into it..."

    history, chat = ui.send("C002", pending, True, history)
    assert "Waiting for a support lead" in chat[-1]["content"]
    assert "Rs 6,499" in chat[-1]["content"]

    note, rows, pick = ui.load_queue("test-token")
    assert len(rows) == 1 and rows[0][3] == "6,499"
    ticket_id = pick.value

    done, *_ = ui.decide("test-token", ticket_id, "approve")
    assert "Refunded after approval" in done

    history, chat = ui.check_again("C002", history)
    assert "Refunded after approval" in chat[-1]["content"]
    assert "5-7 business days" in chat[-1]["content"]


def test_lead_side_needs_a_good_token(blender):
    assert "Enter your lead token" in ui.load_queue("")[0]
    assert "isn't valid" in ui.load_queue("wrong")[0]
    with pytest.raises(gr.Error):
        ui.decide("test-token", None, "approve")
    with pytest.raises(gr.Error):
        ui.reset("wrong")


def test_model_failure_shows_a_message_not_a_crash(blender, monkeypatch):
    def boom(*_):
        raise RuntimeError("rate limit")
    monkeypatch.setattr(blender, "create", boom)
    history, chat = ui.send("C002", "order 4471 cracked", True, {})
    assert chat[-1]["content"] == ui.NOT_SENT


def test_reset_clears_chats_and_gone_tickets_say_so(blender):
    history, _ = ui.send("C002", "order 4471 cracked", True, {})
    blender.reset("test-token")
    history, chat = ui.check_again("C002", history)
    assert "demo data was reset" in chat[-1]["content"]

    note, history, chat, *_ = ui.reset("test-token")
    assert history == {} and chat == []


def test_switching_customer_keeps_each_chat(blender):
    history, _ = ui.send("C002", "order 4471 cracked", True, {})
    assert ui.switch_customer("C001", history) == []
    assert len(ui.switch_customer("C002", history)) == 2
    assert "4471" in ui.use_sample("C002")


def test_ui_builds(blender):
    assert isinstance(ui.build_ui(), gr.Blocks)
