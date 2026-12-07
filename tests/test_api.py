"""API tests: who can see and approve what. Runs on a temp sqlite db with the scripted model."""
import pytest
from fastapi.testclient import TestClient

from app import config
from app import graph as graph_mod
from tests.fakes import ScriptedModel, damaged, full_run, stub_language

LEAD = {"Authorization": "Bearer test-token"}


@pytest.fixture
def client_for(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "app.db")
    monkeypatch.setattr(config, "CHECKPOINT_DB", tmp_path / "ckpt.db")
    monkeypatch.setattr(config, "TRACE_DIR", tmp_path / "traces")
    monkeypatch.setattr(config, "LEAD_TOKENS", {"test-token": "lead-test"})

    def make(order_id: int, amount: int, reply: str) -> TestClient:
        stub_language(monkeypatch, damaged(order_id), reply)
        monkeypatch.setattr(graph_mod, "get_model", lambda: ScriptedModel(full_run(order_id, amount)))
        from app.api import api
        return TestClient(api)
    return make


def test_customer_sees_only_their_own_ticket(client_for):
    text = "Your refund of Rs 1499 has been issued. It reaches your original payment method in 5-7 business days."
    with client_for(4472, 1499, text) as client:
        r = client.post("/tickets", json={"message": "kettle broke, order 4472", "attachments": ["p.jpg"]},
                        headers={"X-Customer-Id": "C001"})
        assert r.status_code == 200 and r.json()["outcome"] == "auto_refund"
        tid = r.json()["ticket_id"]
        assert client.get(f"/tickets/{tid}", headers={"X-Customer-Id": "C001"}).status_code == 200
        assert client.get(f"/tickets/{tid}", headers={"X-Customer-Id": "C002"}).status_code == 404


def test_lead_approves_with_token_and_approver_comes_from_token(client_for):
    text = ("A support lead approved your refund of Rs 6499 and it has been issued. It reaches your original "
            "payment method in 5-7 business days. BlendPro's warranty also offers a free replacement.")
    with client_for(4471, 6499, text) as client:
        r = client.post("/tickets", json={"message": "jar cracked, order 4471", "attachments": ["p.jpg"]},
                        headers={"X-Customer-Id": "C002"})
        tid = r.json()["ticket_id"]
        assert r.json()["status"] == "awaiting_approval"

        assert client.get("/approvals").status_code == 401
        assert client.get("/approvals", headers={"Authorization": "Bearer wrong"}).status_code == 401
        queue = client.get("/approvals", headers=LEAD).json()
        assert [t["ticket_id"] for t in queue] == [tid]

        r = client.post(f"/approvals/{tid}", json={"decision": "approve"}, headers=LEAD)
        assert r.status_code == 200 and r.json()["outcome"] == "refund_after_approval"
        assert client.post(f"/approvals/{tid}", json={"decision": "approve"}, headers=LEAD).status_code == 409

        from app.api import state
        row = state["app"].conn.execute("SELECT approved_by FROM refunds WHERE idempotency_key LIKE ?",
                                        (tid + ":%",)).fetchone()
        assert row["approved_by"] == "lead-test"


def test_unknown_customer_and_bad_input(client_for):
    with client_for(4472, 1499, "ok") as client:
        assert client.post("/tickets", json={"message": "hi"}, headers={"X-Customer-Id": "C999"}).status_code == 404
        assert client.post("/tickets", json={"message": ""}, headers={"X-Customer-Id": "C001"}).status_code == 422
        assert client.post("/tickets", json={"message": "hi"}).status_code == 422
