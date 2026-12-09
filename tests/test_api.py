"""who can see and approve what, on a temp db with the scripted model"""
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
        # just spaces used to get through and reach the model as an empty message
        assert client.post("/tickets", json={"message": "   "}, headers={"X-Customer-Id": "C001"}).status_code == 422
        assert client.post("/tickets", json={"message": "hi"}).status_code == 422


def test_login_routes(client_for):
    with client_for(4472, 1499, "ok") as client:
        def login(kind: str, user_id: str, password: str):
            return client.post(f"/login/{kind}", json={"user_id": user_id, "password": password})

        ok = login("customer", "C002", config.CUSTOMER_PASSWORD)
        assert ok.status_code == 200 and ok.json()["name"] == "Emily Tremblay"
        assert login("staff", "lead-test", "test-token").json() == {"lead_id": "lead-test"}
        assert login("customer", "C002", "test-token").status_code == 401
        assert login("staff", "lead-test", config.CUSTOMER_PASSWORD).status_code == 401
        assert login("staff", "lead-other", "test-token").status_code == 401
        assert login("staff", "lead-test", "tökén").status_code == 401  # used to crash compare_digest
        assert login("customer", "", "x").status_code == 422


def test_http_backend_signs_in_through_the_api(client_for, monkeypatch):
    import httpx

    from ui.backend import HttpBackend, Unauthorized
    with client_for(4472, 1499, "ok") as client:
        # the ui's http backend, pointed at the test app instead of a real server
        monkeypatch.setattr(httpx, "request", lambda method, url, timeout=None, **kw: client.request(method, url, **kw))
        b = HttpBackend("http://testserver")
        assert b.customer_login("C002", config.CUSTOMER_PASSWORD)["name"] == "Emily Tremblay"
        assert b.staff_login("lead-test", "test-token") == "lead-test"
        with pytest.raises(Unauthorized, match="don't match"):
            b.customer_login("C002", "nope")
        assert {o["order_id"] for o in b.orders("C002")} == {4471, 4476}


def test_rejection_note_and_the_customers_order_list(client_for):
    text = ("A support lead reviewed your request and couldn't approve a refund. "
            "BlendPro's warranty may still offer you a free replacement.")
    with client_for(4471, 6499, text) as client:
        r = client.post("/tickets", json={"message": "jar cracked, order 4471", "attachments": ["p.jpg"]},
                        headers={"X-Customer-Id": "C002"})
        tid = r.json()["ticket_id"]
        too_long = {"decision": "reject", "note": "x" * 501}
        assert client.post(f"/approvals/{tid}", json=too_long, headers=LEAD).status_code == 422
        r = client.post(f"/approvals/{tid}", json={"decision": "reject", "note": "Wear from use."}, headers=LEAD)
        assert r.status_code == 200 and r.json()["lead_note"] == "Wear from use."

        orders = client.get("/orders", headers={"X-Customer-Id": "C002"}).json()
        assert next(o for o in orders if o["order_id"] == 4471)["refund"] == {"state": "rejected", "note": "Wear from use."}
        assert client.get("/orders").status_code == 422  # no customer, no list
        assert [t["ticket_id"] for t in client.get("/conversation", headers={"X-Customer-Id": "C002"}).json()] == [tid]
        assert client.get("/conversation", headers={"X-Customer-Id": "C001"}).json() == []
        # the list behind the login screen never carries refund details or notes
        assert all("refund" not in o for p in client.get("/customers").json() for o in p["orders"])
