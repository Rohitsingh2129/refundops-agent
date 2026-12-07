"""Streamlit front end. Talks to the API only, never to the graph or db directly.

    streamlit run ui/app.py
"""
import os

import httpx
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
# only set on the public demo, so visitors can try the approval side. never on a real deployment
DEMO_LEAD_TOKEN = os.getenv("DEMO_LEAD_TOKEN", "")

SAMPLES = {
    "C002": "Hi, my BlendPro blender from order 4471 arrived with a cracked jar. I bought it in the holiday sale. Can I still get a refund?",
    "C001": "Order 4472, the kettle's lid hinge snapped on first use. Refund please.",
    "C003": "My air fryer from order 4473 stopped working. I want my money back.",
    "C004": "I changed my mind about the air fryer from order 4477, please refund it.",
    "C005": "The BlendPro blender from order 4479 came with a broken blade assembly. Refund please.",
    "C006": "Order 4482, the air fryer basket arrived dented. Can I get a refund?",
}

OUTCOME_LABEL = {
    "auto_refund": ("Refunded", "green"), "refund_after_approval": ("Refunded after approval", "green"),
    "refund_rejected_by_lead": ("Rejected by lead", "red"), "ask_for_info": ("Needs more info", "orange"),
    "info_only": ("Status answered", "blue"), "escalate": ("Handed to a human", "orange"),
    "refuse": ("Refused", "red"),
}

st.set_page_config(page_title="HomeNest Support", layout="centered")


def call(method: str, path: str, **kw) -> httpx.Response:
    return httpx.request(method, f"{API}{path}", timeout=180, **kw)


@st.cache_data(ttl=60)
def customers() -> list[dict]:
    return call("GET", "/customers").json()


def badge(outcome: str | None, status: str) -> str:
    if status == "awaiting_approval":
        return ":orange-background[Waiting for a support lead]"
    label, color = OUTCOME_LABEL.get(outcome or "", ((outcome or "").replace("_", " ").capitalize(), "red"))
    return f":{color}-background[{label}]"


def show_ticket(t: dict) -> None:
    st.markdown(f"{badge(t['outcome'], t['status'])}  `{t['ticket_id']}`")
    if t["status"] == "awaiting_approval":
        req = t["approval_request"]
        st.write(f"This refund of Rs {req['amount_inr']:,} is above Rs 5,000, so a support lead has to approve it "
                 "before any money moves. Switch to the lead view to decide.")
    if t.get("reply"):
        st.write(t["reply"])
    if t.get("citations"):
        st.caption("Policy sections: " + ", ".join(t["citations"]))


def customer_view() -> None:
    people = customers()
    labels = {p["customer_id"]: f"{p['name']} ({p['region']}), orders {', '.join(map(str, p['orders']))}" for p in people}
    cid = st.selectbox("Signed in as", list(labels), format_func=labels.get)
    photo = st.checkbox("Attach a photo of the damage", value=True)
    history = st.session_state.setdefault("history", {}).setdefault(cid, [])

    for item in history:
        with st.chat_message("user"):
            st.write(item["message"])
        with st.chat_message("assistant"):
            show_ticket(item["ticket"])
            if item["ticket"]["status"] == "awaiting_approval" and st.button("Check again", key=item["ticket"]["ticket_id"]):
                r = call("GET", f"/tickets/{item['ticket']['ticket_id']}", headers={"X-Customer-Id": cid})
                item["ticket"] = r.json()
                st.rerun()

    sample = SAMPLES.get(cid)
    use_sample = sample and st.button(f"Try: “{sample[:70]}...”", type="secondary")
    message = st.chat_input("Describe the problem with your order") or (sample if use_sample else None)
    if message:
        with st.spinner("Looking into it..."):
            r = call("POST", "/tickets", headers={"X-Customer-Id": cid},
                     json={"message": message, "attachments": ["photo.jpg"] if photo else []})
        if r.status_code != 200:
            st.error(f"Something went wrong ({r.status_code}): {r.text}")
            return
        history.append({"message": message, "ticket": r.json()})
        st.rerun()


def lead_view() -> None:
    if DEMO_LEAD_TOKEN:
        st.caption("Demo mode: the lead token is filled in for you. A real deployment keeps it secret.")
    token = st.text_input("Lead token", value=DEMO_LEAD_TOKEN, type="password", help="Set on the server with LEAD_TOKENS")
    if not token:
        st.info("Enter your lead token to see refunds waiting for approval.")
        return
    auth = {"Authorization": f"Bearer {token}"}
    r = call("GET", "/approvals", headers=auth)
    if r.status_code == 401:
        st.error("That token isn't valid.")
        return
    queue = r.json()
    st.subheader(f"Waiting for approval ({len(queue)})")
    if not queue:
        st.write("Nothing waiting. Refunds above Rs 5,000 land here.")
    for t in queue:
        req = t["approval_request"]
        with st.container(border=True):
            st.markdown(f"**Rs {req['amount_inr']:,}** on order **{req['order_id']}**, customer {req['customer_id']}, "
                        f"reason: {req['reason']}  \n`{t['ticket_id']}`")
            st.caption(t["message"])
            a, b = st.columns(2)
            for col, decision in ((a, "approve"), (b, "reject")):
                if col.button(decision.capitalize(), key=f"{decision}-{t['ticket_id']}", use_container_width=True,
                              type="primary" if decision == "approve" else "secondary"):
                    with st.spinner("Resuming the ticket..."):
                        res = call("POST", f"/approvals/{t['ticket_id']}", headers=auth, json={"decision": decision})
                    if res.status_code == 200:
                        st.success(f"Done: {res.json()['outcome']}")
                    else:
                        st.error(res.text)
                    st.rerun()

    st.divider()
    if st.button("Reset demo data"):
        call("POST", "/demo/reset", headers=auth)
        st.session_state.pop("history", None)
        st.cache_data.clear()
        st.success("Demo data reset.")


st.title("HomeNest Support")
st.caption("A refund agent with guardrails: money rules live in code, big refunds wait for a human, "
           "and every reply is checked against the database before it's sent.")
role = st.radio("View", ["Customer", "Support lead"], horizontal=True, label_visibility="collapsed")
try:
    # a plain if on purpose, streamlit prints the value of any bare expression on the page
    if role == "Customer":
        customer_view()
    else:
        lead_view()
except httpx.ConnectError:
    st.error(f"Can't reach the API at {API}. Start it with: uvicorn app.api:api")
