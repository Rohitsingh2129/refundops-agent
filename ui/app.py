"""Gradio front end: customer chat on one tab, the lead approval queue on the other.

With API_URL set it talks to the FastAPI app over HTTP. Without it, it runs the ticket service in
this process, which is how it runs on a hugging face space.

    python ui/app.py
"""
import logging
import os
import re
import shutil
import sys
from functools import cache
from pathlib import Path

import gradio as gr
from PIL import Image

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

from app import config  # noqa: E402
from ui.backend import BackendError, HttpBackend, LocalBackend, Unauthorized  # noqa: E402

log = logging.getLogger("ui")

API_URL = os.getenv("API_URL", "")
# only set on the public demo, so visitors can try the approval side. never on a real deployment
DEMO_LEAD_TOKEN = os.getenv("DEMO_LEAD_TOKEN", "")
REPO_URL = "https://github.com/Rohitsingh2129/refundops-agent"

# photos live next to their ticket so the lead can look at them before approving.
# only this folder gets served, never the rest of DATA_DIR, the databases sit there
PHOTO_DIR = config.DATA_DIR / "attachments"
MAX_PHOTOS = 5
PHOTO_EXT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "GIF": ".gif", "BMP": ".bmp"}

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
    "refund_rejected_by_lead": "Rejected by a support lead", "ask_for_info": "Needs more information",
    "info_only": "Status update", "escalate": "Passed to a support agent", "refuse": "Can't help with this",
    "deny_already_refunded": "Already refunded", "deny_final_sale": "Not refundable, final sale",
    "deny_not_delivered": "Not delivered yet", "deny_not_found": "Order not found",
    "deny_regional_deadline": "Past the reporting deadline", "deny_window": "Past the return window",
}
REGIONS = {"IN": "India", "CA": "Canada"}

QUEUE_HEADERS = ["Ticket", "Order", "Customer", "Amount", "Reason", "Photos"]
NOT_SENT = "Sorry, the agent couldn't finish that one. The model service may be busy or out of its daily quota, so try again in a bit."

THEME = gr.themes.Default(primary_hue="indigo", neutral_hue="slate", radius_size="md").set(
    body_background_fill="*neutral_50", block_shadow="none", block_border_width="1px")

CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }
#brand { display: flex; align-items: center; justify-content: space-between; gap: 16px;
         padding: 18px 4px 14px; border-bottom: 1px solid var(--border-color-primary); }
#brand .name { font-size: 1.4rem; font-weight: 600; color: var(--body-text-color); }
#brand .sub { font-size: .92rem; color: var(--body-text-color-subdued); margin-top: 2px; }
#brand .tag { font-size: .78rem; padding: 4px 12px; border-radius: 999px; white-space: nowrap;
              background: var(--color-accent-soft); color: var(--color-accent); font-weight: 600; }
.muted, .muted p { color: var(--body-text-color-subdued) !important; font-size: .88rem !important; }
#foot { text-align: center; padding: 12px 0 4px; }
#chat .message.component { width: fit-content !important; max-width: 340px !important; }
#chat .image-container img { max-height: 200px !important; width: auto !important; max-width: 100% !important;
                             object-fit: contain; }
"""

BRAND = """
<div id="brand">
  <div>
    <div class="name">HomeNest Support</div>
    <div class="sub">Refund agent with policy checks and human approval</div>
  </div>
  <span class="tag">Demo, synthetic data</span>
</div>
"""


@cache
def backend() -> HttpBackend | LocalBackend:
    # one shared backend for every visitor, built once per process
    if API_URL:
        return HttpBackend(API_URL)
    from app.service import open_app
    if config.RESET_ON_START:
        shutil.rmtree(PHOTO_DIR, ignore_errors=True)
    return LocalBackend(open_app(reset=config.RESET_ON_START))


# photos

def check_photos(paths: list[str]) -> list[tuple[str, str]]:
    # the agent counts any attachment as a photo of the damage, so each one has to really be an image
    if len(paths) > MAX_PHOTOS:
        raise gr.Error(f"You can attach up to {MAX_PHOTOS} photos per message.")
    checked = []
    for path in paths:
        try:
            with Image.open(path) as im:
                fmt = im.format
                im.verify()
        except Exception:
            fmt = None
        if fmt not in PHOTO_EXT:
            raise gr.Error(f"{Path(path).name} doesn't look like a photo. Attach JPG, PNG or WebP images.")
        checked.append((path, PHOTO_EXT[fmt]))
    return checked


def photo_names(checked: list[tuple[str, str]]) -> list[str]:
    # our own names, never the uploaded file names
    return [f"photo-{i}{ext}" for i, (_, ext) in enumerate(checked, 1)]


def ticket_folder(ticket_id: str) -> Path:
    if not re.fullmatch(r"T-[0-9a-f]+", ticket_id):
        raise ValueError(f"odd ticket id {ticket_id!r}")
    return PHOTO_DIR / ticket_id


def save_photos(ticket_id: str, checked: list[tuple[str, str]]) -> list[str]:
    folder = ticket_folder(ticket_id)
    folder.mkdir(parents=True, exist_ok=True)
    saved = []
    for (src, _), name in zip(checked, photo_names(checked)):
        shutil.copyfile(src, folder / name)
        saved.append(str(folder / name))
    return saved


def photos_for(ticket_id: str) -> list[str]:
    folder = ticket_folder(ticket_id)
    return [str(p) for p in sorted(folder.glob("photo-*"))] if folder.is_dir() else []


# rendering

def status_label(t: dict) -> str:
    if t["status"] == "awaiting_approval":
        return "Waiting for a support lead"
    outcome = t.get("outcome") or ""
    return OUTCOME_LABEL.get(outcome, outcome.replace("_", " ").capitalize())


def ticket_markdown(t: dict) -> str:
    parts = [f"**{status_label(t)}**"]
    if t["status"] == "awaiting_approval":
        amount = t["approval_request"]["amount_inr"]
        parts.append(f"Your refund of Rs {amount:,} is above Rs 5,000, so a support lead checks it before any money "
                     "moves. In this demo you can be that lead: open the Support lead tab.")
    if t.get("reply"):
        parts.append(t["reply"])
    parts.append(f"_Ticket {t['ticket_id']}_")
    return "\n\n".join(parts)


def user_message(text: str, photos: list[str]) -> dict:
    if not photos:
        return {"role": "user", "content": text}
    return {"role": "user", "content": [text, *({"path": p} for p in photos)]}


def to_chat(items: list[dict]) -> list[dict]:
    chat = []
    for item in items:
        chat.append(user_message(item["message"], item.get("photos", [])))
        if "error" in item:
            chat.append({"role": "assistant", "content": item["error"]})
            continue
        t = item["ticket"]
        chat.append({"role": "assistant", "content": ticket_markdown(t)})
        if t.get("citations"):
            chat.append({"role": "assistant", "content": "\n".join(f"- `{c}`" for c in t["citations"]),
                         "metadata": {"title": "Policy sections cited", "status": "done"}})
    return chat


def customers() -> list[dict]:
    return backend().customers()


def customer_card(cid: str) -> str:
    person = next((p for p in customers() if p["customer_id"] == cid), None)
    if person is None:
        return ""
    lines = [f"**{person['name']}**, {REGIONS.get(person['region'], person['region'])}", "", "**Orders**"]
    for o in person["orders"]:
        lines.append(f"- **{o['order_id']}** {o['product']}  \n  Rs {o['amount_inr']:,}, {o['status']}")
    return "\n".join(lines)


# customer tab

def switch_customer(cid: str, history: dict):
    return to_chat(history.get(cid, [])), customer_card(cid)


def use_sample(cid: str) -> dict:
    return {"text": SAMPLES.get(cid, ""), "files": []}


def show_pending(cid: str, value: dict | None, history: dict):
    # put the message on screen straight away, the agent can take a while
    value = value or {}
    text = (value.get("text") or "").strip()
    files = value.get("files") or []
    if not text:
        raise gr.Error("Tell us what went wrong" + (" along with the photos." if files else "."))
    if len(text) > 2000:
        raise gr.Error("Please keep the message under 2,000 characters.")
    checked = check_photos(files)
    chat = to_chat(history.get(cid, [])) + [
        user_message(text, [p for p, _ in checked]),
        {"role": "assistant", "content": "Checking your order and our refund policy.",
         "metadata": {"title": "Working on it", "status": "pending"}},
    ]
    return chat, {"text": "", "files": []}, {"text": text, "photos": checked}


def send(cid: str, pending: dict | None, history: dict):
    if not pending:
        return history, to_chat(history.get(cid, []))
    items = history.setdefault(cid, [])
    checked = pending["photos"]
    item = {"message": pending["text"], "photos": [p for p, _ in checked]}
    try:
        ticket = backend().create(cid, pending["text"], photo_names(checked))
        item["ticket"] = ticket
        item["photos"] = save_photos(ticket["ticket_id"], checked)
    except BackendError as e:
        item["error"] = f"Sorry, that didn't go through: {e}"
    except Exception:
        log.exception("ticket failed")
        item["error"] = NOT_SENT
    items.append(item)
    return history, to_chat(items)


def clear_chat(cid: str, history: dict) -> dict:
    # the trash icon only empties the screen, so forget the stored chat too. the tickets stay
    history.pop(cid, None)
    return history


def check_again(cid: str, history: dict):
    for item in history.get(cid, []):
        if "ticket" in item and item["ticket"]["status"] == "awaiting_approval":
            try:
                item["ticket"] = backend().get(cid, item["ticket"]["ticket_id"])
            except BackendError:
                # someone hit reset demo data and the ticket went with it
                del item["ticket"]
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
        rows.append([t["ticket_id"], req["order_id"], req["customer_id"], f"Rs {req['amount_inr']:,}",
                     req["reason"], len(photos_for(t["ticket_id"]))])
        choices.append((f"{t['ticket_id']}, Rs {req['amount_inr']:,} on order {req['order_id']}", t["ticket_id"]))
    return f"**{len(queue)} waiting for approval**", rows, gr.Dropdown(choices=choices, value=choices[0][1])


def show_review(token: str, ticket_id: str | None):
    if not token or not ticket_id:
        return "Pick a ticket to review it here.", []
    try:
        t = next((q for q in backend().approvals(token) if q["ticket_id"] == ticket_id), None)
    except Unauthorized:
        return "", []
    if t is None:
        return "That ticket isn't waiting for approval any more.", []
    req = t["approval_request"]
    photos = photos_for(ticket_id)
    quote = "\n".join(f"> {line}" for line in (t["message"] or "").splitlines())
    details = (f"### Rs {req['amount_inr']:,} refund\n"
               f"Order **{req['order_id']}**, customer **{req['customer_id']}**, reason **{req['reason']}**\n\n"
               f"{quote}\n\n"
               + (f"{len(photos)} photo(s) attached." if photos else "No photos attached."))
    return details, photos


def decide(token: str, ticket_id: str | None, decision: str):
    if not ticket_id:
        raise gr.Error("Pick a ticket first.")
    try:
        result = backend().decide(token, ticket_id, decision)
        done = f"Ticket {ticket_id}: **{status_label(result)}**"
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
    shutil.rmtree(PHOTO_DIR, ignore_errors=True)
    # every customer's chat points at tickets that no longer exist
    return "Demo data reset.", {}, [], *load_queue(token)


def build_ui() -> gr.Blocks:
    people = customers()
    choices = [(f"{p['name']} ({REGIONS.get(p['region'], p['region'])})", p["customer_id"]) for p in people]
    first = "C002" if any(c == "C002" for _, c in choices) else choices[0][1]

    with gr.Blocks(title="HomeNest Support", analytics_enabled=False) as demo:
        gr.HTML(BRAND, js_on_load=None)
        history = gr.State({})
        pending = gr.State(None)

        with gr.Tabs():
            with gr.Tab("Customer") as customer_tab:
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=260):
                        customer = gr.Dropdown(choices=choices, value=first, label="Signed in as")
                        card = gr.Markdown(customer_card(first))
                        sample_btn = gr.Button("Use a sample message", size="sm")
                        refresh_btn = gr.Button("Refresh status", size="sm")
                        gr.Markdown("Attach a photo when something arrived damaged. Refunds above Rs 5,000 "
                                    "wait for a support lead before any money moves.", elem_classes="muted")
                    with gr.Column(scale=3):
                        chat = gr.Chatbot(height=540, layout="bubble", feedback_options=None, show_label=False,
                                          elem_id="chat", buttons=["copy"], allow_file_downloads=False,
                                          placeholder="**How can we help?**\n\nTell us what went wrong with "
                                                      "your order. Attach photos if it arrived damaged.")
                        box = gr.MultimodalTextbox(file_types=["image"], file_count="multiple", sources=["upload"],
                                                   placeholder="Describe the problem. Use the clip to attach photos.",
                                                   show_label=False, max_plain_text_length=2000)

            with gr.Tab("Support lead") as lead_tab:
                gr.Markdown("Refunds above Rs 5,000 wait here. The agent has already checked eligibility and the "
                            "amount. You decide whether the money moves.", elem_classes="muted")
                if DEMO_LEAD_TOKEN:
                    gr.Markdown("Demo mode: the lead token is filled in so you can try approvals. "
                                "A real deployment keeps it secret.", elem_classes="muted")
                token = gr.Textbox(value=DEMO_LEAD_TOKEN, type="password", label="Lead token")
                with gr.Row(equal_height=True):
                    queue_note = gr.Markdown()
                    load_btn = gr.Button("Refresh queue", size="sm", scale=0, min_width=140)
                queue = gr.Dataframe(headers=QUEUE_HEADERS, value=[], interactive=False, wrap=True)
                with gr.Row(equal_height=False):
                    with gr.Column(scale=2):
                        pick = gr.Dropdown(choices=[], label="Review ticket")
                        details = gr.Markdown("Pick a ticket to review it here.")
                        with gr.Row():
                            approve_btn = gr.Button("Approve refund", variant="primary")
                            reject_btn = gr.Button("Reject", variant="stop")
                        result = gr.Markdown()
                    with gr.Column(scale=3):
                        photos = gr.Gallery(label="Customer photos", columns=3, height=320, object_fit="contain",
                                            interactive=False, buttons=["fullscreen"], fit_columns=False)
                with gr.Accordion("Demo tools", open=False):
                    reset_btn = gr.Button("Reset demo data", size="sm", variant="secondary")

        gr.Markdown(f"All customers, orders and policies are synthetic. Money rules are enforced in code, "
                    f"and every reply is checked against the database before it's sent. "
                    f"[Source on GitHub]({REPO_URL})", elem_id="foot", elem_classes="muted")

        customer.change(switch_customer, [customer, history], [chat, card])
        sample_btn.click(use_sample, customer, box)
        box.submit(show_pending, [customer, box, history], [chat, box, pending], queue=False) \
            .success(send, [customer, pending, history], [history, chat])
        chat.clear(clear_chat, [customer, history], history)
        refresh_btn.click(check_again, [customer, history], [history, chat], show_progress="minimal")
        customer_tab.select(check_again, [customer, history], [history, chat], show_progress="hidden")

        queue_outputs = [queue_note, queue, pick]
        lead_tab.select(load_queue, token, queue_outputs)
        load_btn.click(load_queue, token, queue_outputs)
        token.submit(load_queue, token, queue_outputs)
        pick.change(show_review, [token, pick], [details, photos])
        approve_btn.click(lambda tok, tid: decide(tok, tid, "approve"), [token, pick], [result, *queue_outputs])
        reject_btn.click(lambda tok, tid: decide(tok, tid, "reject"), [token, pick], [result, *queue_outputs])
        reset_btn.click(reset, token, [result, history, chat, *queue_outputs])
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    # building it here means the policy index loads before the first visitor shows up.
    # zerogpu spaces default the queue to one waiting request, which bounces a second visitor, so set it
    build_ui().queue(max_size=20).launch(theme=THEME, css=CSS, footer_links=[], max_file_size="10mb",
                                         allowed_paths=[str(PHOTO_DIR)])
