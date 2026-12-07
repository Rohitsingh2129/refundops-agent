"""The in-process backend the UI uses on a hugging face space has to keep the same rules as the API."""
import pytest

from app import config
from app import graph as graph_mod
from app.service import open_app
from tests.fakes import ScriptedModel, damaged, full_run, stub_language
from ui.backend import BackendError, LocalBackend, Unauthorized


@pytest.fixture
def backend_for(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "app.db")
    monkeypatch.setattr(config, "CHECKPOINT_DB", tmp_path / "ckpt.db")
    monkeypatch.setattr(config, "TRACE_DIR", tmp_path / "traces")
    monkeypatch.setattr(config, "LEAD_TOKENS", {"test-token": "lead-test"})

    def make(order_id: int, amount: int, reply: str) -> LocalBackend:
        stub_language(monkeypatch, damaged(order_id), reply)
        monkeypatch.setattr(graph_mod, "get_model", lambda: ScriptedModel(full_run(order_id, amount)))
        return LocalBackend(open_app(reset=True))
    return make


def test_same_rules_as_the_api(backend_for):
    text = ("A support lead approved your refund of Rs 6499 and it has been issued. It reaches your original "
            "payment method in 5-7 business days. BlendPro's warranty also offers a free replacement.")
    b = backend_for(4471, 6499, text)
    t = b.create("C002", "jar cracked, order 4471", ["p.jpg"])
    assert t["status"] == "awaiting_approval"

    with pytest.raises(BackendError):
        b.get("C001", t["ticket_id"])  # someone else's ticket
    with pytest.raises(Unauthorized):
        b.approvals("wrong")
    assert [q["ticket_id"] for q in b.approvals("test-token")] == [t["ticket_id"]]

    done = b.decide("test-token", t["ticket_id"], "approve")
    assert done["outcome"] == "refund_after_approval"
    row = b.app.conn.execute("SELECT approved_by FROM refunds WHERE idempotency_key LIKE ?",
                             (t["ticket_id"] + ":%",)).fetchone()
    assert row["approved_by"] == "lead-test"
    with pytest.raises(BackendError):
        b.decide("test-token", t["ticket_id"], "approve")  # second click


def test_bad_input_and_reset(backend_for):
    b = backend_for(4472, 1499, "ok")
    with pytest.raises(BackendError):
        b.create("C001", "   ", [])
    with pytest.raises(BackendError):
        b.create("C999", "hi", [])
    with pytest.raises(Unauthorized):
        b.reset("wrong")
    b.reset("test-token")
    assert len(b.customers()) == 6
