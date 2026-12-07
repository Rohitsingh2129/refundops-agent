"""Streamlit front end.

With API_URL set it talks to the FastAPI app over HTTP. Without it, it runs the ticket service in
this process, which is how it runs on streamlit community cloud.

    streamlit run ui/app.py
"""
import os
import sys
from pathlib import Path

import streamlit as st

# streamlit cloud runs from the repo root but only puts ui/ on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def secrets_to_env() -> None:
    # streamlit cloud keeps settings in st.secrets, the app reads env vars. no secrets file locally is fine
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(key, str(value))
    except Exception:
        pass


secrets_to_env()  # has to run before anything imports app.config

from ui.backend import BackendError, HttpBackend, LocalBackend, Unauthorized  # noqa: E402

API_URL = os.getenv("API_URL", "")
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


@st.cache_resource(show_spinner="Starting up, loading the policy index...")
def local_backend() -> LocalBackend:
    # one shared app for every visitor, built once per process
    from app import config
    from app.service import open_app
    return LocalBackend(open_app(reset=config.RESET_ON_START))


def backend():
    return HttpBackend(API_URL) if API_URL else local_backend()


@st.cache_data(ttl=60)
def customers() -> list[dict]:
    return backend().customers()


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
                item["ticket"] = backend().get(cid, item["ticket"]["ticket_id"])
                st.rerun()

    sample = SAMPLES.get(cid)
    use_sample = sample and st.button(f"Try: “{sample[:70]}...”", type="secondary")
    message = st.chat_input("Describe the problem with your order") or (sample if use_sample else None)
    if message:
        with st.spinner("Looking into it..."):
            ticket = backend().create(cid, message, ["photo.jpg"] if photo else [])
        history.append({"message": message, "ticket": ticket})
        st.rerun()


def lead_view() -> None:
    if DEMO_LEAD_TOKEN:
        st.caption("Demo mode: the lead token is filled in for you. A real deployment keeps it secret.")
    token = st.text_input("Lead token", value=DEMO_LEAD_TOKEN, type="password", help="Set on the server with LEAD_TOKENS")
    if not token:
        st.info("Enter your lead token to see refunds waiting for approval.")
        return
    try:
        queue = backend().approvals(token)
    except Unauthorized as e:
        st.error(str(e))
        return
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
                        result = backend().decide(token, t["ticket_id"], decision)
                    st.success(f"Done: {result['outcome']}")
                    st.rerun()

    st.divider()
    if st.button("Reset demo data"):
        backend().reset(token)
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
except BackendError as e:
    st.error(str(e))
