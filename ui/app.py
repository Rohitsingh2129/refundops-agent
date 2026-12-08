"""Gradio front end: customer chat on one tab, the lead approval queue on the other.

With API_URL set it talks to the FastAPI app over HTTP. Without it, it runs the ticket service in
this process, which is how it runs on a hugging face space.

    python ui/app.py
"""
import logging
import os
import sys
from functools import cache
from pathlib import Path

import gradio as gr

try:
    # only installed on hugging face spaces. zerogpu won't start the app unless this package is loaded
    # and at least one function is marked for the gpu, even though nothing here uses a gpu
    import spaces
except ImportError:
    spaces = None

if spaces is not None:
    @spaces.GPU
    def gpu_placeholder() -> None:
        pass

# the space runs this file from the repo root but only puts ui/ on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ui.backend import BackendError, HttpBackend, LocalBackend, Unauthorized  # noqa: E402

log = logging.getLogger("ui")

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
    "auto_refund": "Refunded", "refund_after_approval": "Refunded after approval",
    "refund_rejected_by_lead": "Rejected by lead", "ask_for_info": "Needs more info",
    "info_only": "Status answered", "escalate": "Handed to a human", "refuse": "Refused",
    "deny_already_refunded": "Already refunded", "deny_final_sale": "Not refundable, final sale",
    "deny_not_delivered": "Not delivered yet", "deny_not_found": "Order not found",
    "deny_regional_deadline": "Past the reporting deadline", "deny_window": "Past the return window",
}

QUEUE_HEADERS = ["Ticket", "Order", "Customer", "Amount (Rs)", "Reason", "Customer message"]
NOT_SENT = "Sorry, the agent couldn't finish that one. The model service may be busy or out of its daily quota, so try again in a bit."


@cache
def backend() -> HttpBackend | LocalBackend:
    # one shared backend for every visitor, built once per process
    if API_URL:
        return HttpBackend(API_URL)
    from app import config
    from app.service import open_app
    return LocalBackend(open_app(reset=config.RESET_ON_START))


def status_label(t: dict) -> str:
    if t["status"] == "awaiting_approval":
        return "Waiting for a support lead"
    outcome = t.get("outcome") or ""
    return OUTCOME_LABEL.get(outcome, outcome.replace("_", " ").capitalize())


def ticket_markdown(t: dict) -> str:
    parts = [f"**{status_label(t)}**, ticket `{t['ticket_id']}`"]
    if t["status"] == "awaiting_approval":
        req = t["approval_request"]
        parts.append(f"This refund of Rs {req['amount_inr']:,} is above Rs 5,000, so a support lead has to approve it "
                     "before any money moves. Decide it on the Support lead tab, then press Check again.")
    if t.get("reply"):
        parts.append(t["reply"])
    if t.get("citations"):
        parts.append("_Policy sections: " + ", ".join(t["citations"]) + "_")
    return "\n\n".join(parts)


def to_chat(items: list[dict]) -> list[dict]:
    chat = []
    for item in items:
        chat.append({"role": "user", "content": item["message"]})
        chat.append({"role": "assistant", "content": item.get("error") or ticket_markdown(item["ticket"])})
    return chat


def customer_choices() -> list[tuple[str, str]]:
    return [(f"{p['name']} ({p['region']}), orders {', '.join(map(str, p['orders']))}", p["customer_id"])
            for p in backend().customers()]


# customer tab

def switch_customer(cid: str, history: dict) -> list[dict]:
    return to_chat(history.get(cid, []))


def use_sample(cid: str) -> str:
    return SAMPLES.get(cid, "")


def show_pending(cid: str, message: str, history: dict):
    # put the message on screen straight away, the agent can take a while
    message = (message or "").strip()
    if not message:
        return to_chat(history.get(cid, [])), "", ""
    chat = to_chat(history.get(cid, [])) + [{"role": "user", "content": message},
                                            {"role": "assistant", "content": "Looking into it..."}]
    return chat, "", message


def send(cid: str, message: str, photo: bool, history: dict):
    if not message:
        return history, to_chat(history.get(cid, []))
    items = history.setdefault(cid, [])
    try:
        items.append({"message": message, "ticket": backend().create(cid, message, ["photo.jpg"] if photo else [])})
    except BackendError as e:
        items.append({"message": message, "error": f"Sorry, that didn't go through: {e}"})
    except Exception:
        log.exception("ticket failed")
        items.append({"message": message, "error": NOT_SENT})
    return history, to_chat(items)


def check_again(cid: str, history: dict):
    for item in history.get(cid, []):
        if "ticket" in item and item["ticket"]["status"] == "awaiting_approval":
            try:
                item["ticket"] = backend().get(cid, item["ticket"]["ticket_id"])
            except BackendError:
                # someone hit reset demo data and the ticket went with it
                item["error"] = "This ticket is gone, the demo data was reset."
    return history, to_chat(history.get(cid, []))


# lead tab

def load_queue(token: str):
    empty = gr.Dropdown(choices=[], value=None)
    if not token:
        return "Enter your lead token to see refunds waiting for approval.", [], empty
    try:
        queue = backend().approvals(token)
    except Unauthorized as e:
        return f"**{e}**", [], empty
    if not queue:
        return "Nothing waiting. Refunds above Rs 5,000 land here.", [], empty
    rows, choices = [], []
    for t in queue:
        req = t["approval_request"]
        rows.append([t["ticket_id"], req["order_id"], req["customer_id"], f"{req['amount_inr']:,}", req["reason"], t["message"]])
        choices.append((f"Rs {req['amount_inr']:,} on order {req['order_id']} ({t['ticket_id']})", t["ticket_id"]))
    return f"**Waiting for approval: {len(queue)}**", rows, gr.Dropdown(choices=choices, value=choices[0][1])


def decide(token: str, ticket_id: str | None, decision: str):
    if not ticket_id:
        raise gr.Error("Pick a ticket first.")
    try:
        result = backend().decide(token, ticket_id, decision)
        done = f"Ticket `{ticket_id}`: **{status_label(result)}**"
    except BackendError as e:
        done = f"**{e}**"
    except Exception:
        log.exception("decision failed")
        done = f"**{NOT_SENT}**"
    return done, *load_queue(token)


def reset(token: str):
    try:
        backend().reset(token)
    except BackendError as e:
        raise gr.Error(str(e))
    # every customer's chat points at tickets that no longer exist
    return "Demo data reset.", {}, [], *load_queue(token)


def build_ui() -> gr.Blocks:
    choices = customer_choices()
    first = "C002" if any(c == "C002" for _, c in choices) else choices[0][1]

    with gr.Blocks(title="HomeNest Support", analytics_enabled=False) as demo:
        gr.Markdown("# HomeNest Support\nA refund agent with guardrails: money rules live in code, big refunds "
                    "wait for a human, and every reply is checked against the database before it's sent.")
        history = gr.State({})
        pending = gr.State("")

        with gr.Tab("Customer"):
            with gr.Row():
                customer = gr.Dropdown(choices=choices, value=first, label="Signed in as", scale=3)
                photo = gr.Checkbox(value=True, label="Attach a photo of the damage", scale=1)
            chat = gr.Chatbot(height=460, feedback_options=None, placeholder="Describe the problem with your order below.")
            message = gr.Textbox(placeholder="Describe the problem with your order", show_label=False,
                                 submit_btn="Send", max_length=2000)
            with gr.Row():
                sample_btn = gr.Button("Fill in a sample message", size="sm")
                check_btn = gr.Button("Check again", size="sm")

        with gr.Tab("Support lead") as lead_tab:
            if DEMO_LEAD_TOKEN:
                gr.Markdown("Demo mode: the lead token is filled in for you. A real deployment keeps it secret.")
            token = gr.Textbox(value=DEMO_LEAD_TOKEN, type="password", label="Lead token")
            load_btn = gr.Button("Load queue", size="sm")
            queue_note = gr.Markdown()
            queue = gr.Dataframe(headers=QUEUE_HEADERS, value=[], interactive=False, wrap=True)
            pick = gr.Dropdown(choices=[], label="Ticket to decide")
            with gr.Row():
                approve_btn = gr.Button("Approve", variant="primary")
                reject_btn = gr.Button("Reject", variant="stop")
            result = gr.Markdown()
            reset_btn = gr.Button("Reset demo data", size="sm")

        customer.change(switch_customer, [customer, history], chat)
        sample_btn.click(use_sample, customer, message)
        message.submit(show_pending, [customer, message, history], [chat, message, pending], queue=False) \
            .then(send, [customer, pending, photo, history], [history, chat])
        check_btn.click(check_again, [customer, history], [history, chat])

        queue_outputs = [queue_note, queue, pick]
        lead_tab.select(load_queue, token, queue_outputs)
        load_btn.click(load_queue, token, queue_outputs)
        token.submit(load_queue, token, queue_outputs)
        approve_btn.click(lambda tok, tid: decide(tok, tid, "approve"), [token, pick], [result, *queue_outputs])
        reject_btn.click(lambda tok, tid: decide(tok, tid, "reject"), [token, pick], [result, *queue_outputs])
        reset_btn.click(reset, token, [result, history, chat, *queue_outputs])
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    # building it here means the policy index loads before the first visitor shows up.
    # zerogpu spaces default the queue to one waiting request, which bounces a second visitor, so set it
    build_ui().queue(max_size=20).launch(theme=gr.themes.Soft(), footer_links=["gradio", "settings"])
