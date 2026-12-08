"""What the UI needs from the ticket service, two ways to get them.

HttpBackend talks to the FastAPI app (docker compose, any host that runs both).
LocalBackend runs the same ticket service inside the ui process, for hosts that only run the ui,
like a hugging face space. Both enforce the same rules: customers only see their own tickets, and lead
actions need a valid lead token. Login checks go through here too, so the password rules live in one place.
"""
import httpx

from app import tickets
from app.service import App, check_customer, check_staff, customer_orders, lead_for, list_customers, reset_data


class BackendError(Exception):
    pass


class Unauthorized(BackendError):
    pass


WRONG_LOGIN = "That ID and password don't match."


class HttpBackend:
    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def _call(self, method: str, path: str, denied: str = "That token isn't valid.", **kw):
        try:
            r = httpx.request(method, f"{self.url}{path}", timeout=180, **kw)
        except httpx.ConnectError:
            raise BackendError(f"Can't reach the API at {self.url}. Start it with: uvicorn app.api:api")
        if r.status_code == 401:
            raise Unauthorized(denied)
        if r.status_code != 200:
            raise BackendError(f"{r.status_code}: {r.text}")
        return r.json()

    def customers(self) -> list[dict]:
        return self._call("GET", "/customers")

    def customer_login(self, customer_id: str, password: str) -> dict:
        return self._call("POST", "/login/customer", denied=WRONG_LOGIN,
                          json={"user_id": customer_id, "password": password})

    def staff_login(self, staff_id: str, password: str) -> str:
        return self._call("POST", "/login/staff", denied=WRONG_LOGIN,
                          json={"user_id": staff_id, "password": password})["lead_id"]

    def create(self, customer_id: str, message: str, attachments: list[str]) -> dict:
        return self._call("POST", "/tickets", headers={"X-Customer-Id": customer_id},
                          json={"message": message, "attachments": attachments})

    def get(self, customer_id: str, ticket_id: str) -> dict:
        return self._call("GET", f"/tickets/{ticket_id}", headers={"X-Customer-Id": customer_id})

    def orders(self, customer_id: str) -> list[dict]:
        return self._call("GET", "/orders", headers={"X-Customer-Id": customer_id})

    def conversation(self, customer_id: str) -> list[dict]:
        return self._call("GET", "/conversation", headers={"X-Customer-Id": customer_id})

    def approvals(self, token: str) -> list[dict]:
        return self._call("GET", "/approvals", headers={"Authorization": f"Bearer {token}"})

    def decide(self, token: str, ticket_id: str, decision: str, note: str | None = None) -> dict:
        return self._call("POST", f"/approvals/{ticket_id}", headers={"Authorization": f"Bearer {token}"},
                          json={"decision": decision, "note": note})

    def reset(self, token: str) -> None:
        self._call("POST", "/demo/reset", headers={"Authorization": f"Bearer {token}"})


class LocalBackend:
    def __init__(self, app: App):
        self.app = app

    def _lead(self, token: str) -> str:
        lead_id = lead_for(token)
        if lead_id is None:
            raise Unauthorized("That token isn't valid.")
        return lead_id

    def customers(self) -> list[dict]:
        return list_customers(self.app.conn)

    def customer_login(self, customer_id: str, password: str) -> dict:
        person = check_customer(self.app.conn, customer_id, password)
        if person is None:
            raise Unauthorized(WRONG_LOGIN)
        return person

    def staff_login(self, staff_id: str, password: str) -> str:
        lead_id = check_staff(staff_id, password)
        if lead_id is None:
            raise Unauthorized(WRONG_LOGIN)
        return lead_id

    def create(self, customer_id: str, message: str, attachments: list[str]) -> dict:
        # same limits the api puts on the request body
        message = message.strip()
        if not message or len(message) > 2000 or len(attachments) > 5:
            raise BackendError("Messages need to be 1 to 2000 characters, with at most 5 attachments.")
        with self.app.lock:
            try:
                return tickets.start_ticket(self.app.graph, self.app.conn, customer_id, message, attachments)
            except tickets.UnknownCustomer:
                raise BackendError("unknown customer")

    def get(self, customer_id: str, ticket_id: str) -> dict:
        view = tickets.get_ticket(self.app.graph, self.app.conn, ticket_id)
        if view is None or view["customer_id"] != customer_id:
            raise BackendError("ticket not found")
        return view

    def orders(self, customer_id: str) -> list[dict]:
        return customer_orders(self.app.conn, customer_id)

    def conversation(self, customer_id: str) -> list[dict]:
        return tickets.latest_conversation(self.app.graph, self.app.conn, customer_id)

    def approvals(self, token: str) -> list[dict]:
        self._lead(token)
        return tickets.pending_approvals(self.app.graph, self.app.conn)

    def decide(self, token: str, ticket_id: str, decision: str, note: str | None = None) -> dict:
        lead_id = self._lead(token)
        if note and len(note) > tickets.MAX_NOTE_CHARS:
            raise BackendError(f"Keep the note under {tickets.MAX_NOTE_CHARS} characters.")
        with self.app.lock:
            try:
                return tickets.decide(self.app.graph, self.app.conn, ticket_id, decision, approver=lead_id, note=note)
            except tickets.NotAwaitingApproval:
                raise BackendError("That ticket isn't waiting for approval any more.")

    def reset(self, token: str) -> None:
        self._lead(token)
        with self.app.lock:
            reset_data(self.app.conn, self.app.saver, self.app.store)
