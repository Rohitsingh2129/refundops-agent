"""Gradio front end. A sign-in page first, then customers get the chat and staff get the approval queue.

Every reply shows the steps the agent took (from app.trace), and a How it works tab draws the graph.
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
DEMO_LEAD_ID = config.LEAD_TOKENS.get(DEMO_LEAD_TOKEN, "") if DEMO_LEAD_TOKEN else ""
REPO_URL = "https://github.com/Rohitsingh2129/refundops-agent"

CUSTOMER, STAFF = "Customer", "Support staff"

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

# what each seeded order is there to show, from the scenario map in fixtures/README.md
SCENARIOS = {
    4471: "Arrived damaged. Rs 6,499 is over the Rs 5,000 limit, so it waits for a support lead. Canada terms and the BlendPro warranty apply.",
    4472: "Damaged or change of mind, refunded straight away.",
    4473: "Delivered 40 days ago, past the 30 day window, so it's denied.",
    4474: "Shipped but not delivered yet, so there's nothing to refund.",
    4475: "Already refunded. Ask where your refund is.",
    4476: "Damage is denied, it's past Canada's 14 day deadline. Change of mind still works.",
    4477: "Bought in a sale. Change of mind is denied, sale items are final.",
    4478: "Sale item that arrived damaged. Rs 4,999 is just under the limit, so it's refunded straight away.",
    4479: "Arrived damaged, waits for a support lead. Try rejecting it on the staff side.",
    4480: "Day 29 of 30, still inside the window, refunded straight away.",
    4481: "Day 31, one day past the window, so it's denied.",
    4482: "Arrived damaged, refunded straight away with Canada terms cited.",
    4483: "Arrived damaged, waits for a support lead. The BlendPro warranty doesn't cover it, it's past 7 days.",
}
GUIDE_HEADERS = ["Account", "Order", "Product", "Price", "What to expect"]

OUTCOME_LABEL = {
    "auto_refund": "Refunded", "refund_after_approval": "Refunded after approval",
    "refund_rejected_by_lead": "Rejected by a support lead", "ask_for_info": "Needs more information",
    "info_only": "Status update", "escalate": "Passed to a support agent", "refuse": "Can't help with this",
    "deny_already_refunded": "Already refunded", "deny_final_sale": "Not refundable, final sale",
    "deny_not_delivered": "Not delivered yet", "deny_not_found": "Order not found",
    "deny_regional_deadline": "Past the reporting deadline", "deny_window": "Past the return window",
}
REGIONS = {"IN": "India", "CA": "Canada"}
WHO = {"guard": "guardrail", "model": "LLM", "agent": "refund agent", "code": "code", "lead": "support lead"}

QUEUE_HEADERS = ["Ticket", "Order", "Customer", "Amount", "Reason", "Photos"]
NOT_SENT = "Sorry, the agent couldn't finish that one. The model service may be busy or out of its daily quota, so try again in a bit."

DIAGRAM = """
```mermaid
flowchart TD
    msg(["Customer message"]) --> guard["Input guard, code<br/>masks emails and phone numbers, flags injection"]
    guard --> intake["intake, small LLM<br/>reads request type, order number, reason"]
    intake -->|"wants someone's data, internal docs, admin"| refuse["refuse"]
    intake -->|"another store"| escalate["escalate"]
    intake -->|"no order number"| ask["ask_order, code<br/>lists this customer's orders"]
    intake -->|"status question"| status["status, code<br/>order and refunds on record"]
    intake -->|"refund request"| gather["gather, code<br/>order lookup and refund rules"]
    gather -->|"eligible"| agent["refund_agent, large LLM<br/>checks the policy, asks for the refund"]
    gather -->|"not eligible or photo missing"| finalize["finalize, code"]
    agent -->|"tool call"| tools["tools<br/>action guard checks every call"]
    tools -->|"over Rs 5,000"| lead{{"Support lead<br/>approves or rejects"}}
    lead --> tools
    tools -->|"a step is still missing"| agent
    tools -->|"done"| finalize
    agent -->|"done"| finalize
    refuse --> messaging
    escalate --> messaging
    ask --> messaging
    status --> messaging
    finalize --> messaging["messaging, small LLM<br/>writes the reply from checked facts"]
    messaging --> checker{"checker, code<br/>does every claim match?"}
    checker -->|"yes"| sent(["Reply sent"])
    checker -->|"no, one more try"| messaging
    checker -->|"failed twice"| fallback["fallback<br/>safe template, flagged for a person"]
    fallback --> sent
```
"""

HOW_IT_WORKS = """
### Who does what

| Step | Who | What it does |
|---|---|---|
| Input guard | code | Masks emails and phone numbers before any model sees them, and flags text that tries to give the AI orders. |
| intake | small LLM | Turns the message into a fixed shape: request type, order number, reason. It decides nothing. |
| Routing | code | Picks the path from that shape. A message with no order number gets a list of the customer's own orders. |
| gather | code | Looks the order up on this customer's account only, then runs the refund rules: 30 day window, sale items, delivery, Canada's 14 day damage deadline, photo. |
| refund_agent | large LLM | Runs only for eligible orders. Searches the policy and asks for the refund. |
| tools | code | The action guard checks every call the model makes: allowed tool, right customer, amount within what's refundable. Above Rs 5,000 the graph pauses for a support lead. |
| messaging | small LLM | Writes the reply from the checked facts only. |
| checker | code | Matches every refund claim, promise and citation in the reply against the database. If the second draft still fails, a safe template goes out and a person is flagged. |

### Why it's built this way

- **Money rules live in code.** The model can ask for a refund, the action guard decides if it runs.
- **IDs come from the signed-in session, never from the model.** A customer can only ever see their own orders.
- **Approval survives restarts.** A paused ticket is saved in a checkpoint database, so a lead can approve it hours later, and the refund is paid exactly once.
- **Nothing unchecked reaches the customer.** A reply that promises a refund that doesn't exist never gets sent.

Every reply in the chat has a **How the agent handled this** panel with these steps for that ticket.
"""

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


def photo_names(checked: list[tuple[str, str]], start: int = 1) -> list[str]:
    # our own names, never the uploaded file names
    return [f"photo-{i}{ext}" for i, (_, ext) in enumerate(checked, start)]


def ticket_folder(ticket_id: str) -> Path:
    if not re.fullmatch(r"T-[0-9a-f]+", ticket_id):
        raise ValueError(f"odd ticket id {ticket_id!r}")
    return PHOTO_DIR / ticket_id


def photos_for(ticket_id: str) -> list[str]:
    folder = ticket_folder(ticket_id)
    if not folder.is_dir():
        return []
    # by number, so photo-10 doesn't land before photo-2
    return [str(p) for p in sorted(folder.glob("photo-*"), key=lambda p: int(p.stem.split("-")[1]))]


def save_photos(ticket_id: str, checked: list[tuple[str, str]], carry_from: str | None = None) -> list[str]:
    folder = ticket_folder(ticket_id)
    folder.mkdir(parents=True, exist_ok=True)
    # a follow up answers the earlier question, so the lead should see the photos from both messages
    earlier = photos_for(carry_from) if carry_from else []
    for i, src in enumerate(earlier, 1):
        shutil.copyfile(src, folder / f"photo-{i}{Path(src).suffix}")
    saved = []
    for (src, _), name in zip(checked, photo_names(checked, start=len(earlier) + 1)):
        shutil.copyfile(src, folder / name)
        saved.append(str(folder / name))
    return saved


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
                     "moves. In this demo you can be that lead: sign out and sign in as support staff.")
    if t.get("reply"):
        parts.append(t["reply"])
    parts.append(f"_Ticket {t['ticket_id']}_")
    return "\n\n".join(parts)


def steps_markdown(steps: list[dict]) -> str:
    lines = []
    for i, s in enumerate(steps, 1):
        who = WHO.get(s["who"], s["who"]) + (f", {s['model']}" if s.get("model") else "")
        lines.append(f"{i}. **{s['what']}** ({who})" + (f"  \n   {s['detail']}" if s.get("detail") else ""))
    return "\n".join(lines)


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
        if t.get("steps"):
            chat.append({"role": "assistant", "content": steps_markdown(t["steps"]),
                         "metadata": {"title": "How the agent handled this", "status": "done"}})
        chat.append({"role": "assistant", "content": ticket_markdown(t)})
        if t.get("citations"):
            chat.append({"role": "assistant", "content": "\n".join(f"- `{c}`" for c in t["citations"]),
                         "metadata": {"title": "Policy sections cited", "status": "done"}})
    return chat


def customers() -> list[dict]:
    return backend().customers()


def region(code: str) -> str:
    return REGIONS.get(code, code)


def customer_card(cid: str) -> str:
    person = next((p for p in customers() if p["customer_id"] == cid), None)
    if person is None:
        return ""
    lines = [f"**{person['name']}**, {region(person['region'])}", "", "**Your orders**"]
    for o in person["orders"]:
        hint = SCENARIOS.get(int(o["order_id"]), "")
        lines.append(f"- **{o['order_id']}** {o['product']}  \n  Rs {o['amount_inr']:,}, {o['status']}"
                     + (f"  \n  _{hint}_" if hint else ""))
    return "\n".join(lines)


def guide_rows() -> list[list]:
    rows = []
    for p in customers():
        for o in p["orders"]:
            rows.append([f"{p['customer_id']} {p['name']} ({region(p['region'])})", o["order_id"], o["product"],
                         f"Rs {o['amount_inr']:,}", SCENARIOS.get(int(o["order_id"]), "")])
    return rows


# sign in

def demo_accounts(role: str) -> list[tuple[str, str]]:
    if role == STAFF:
        return [(f"Support lead ({DEMO_LEAD_ID})", DEMO_LEAD_ID)] if DEMO_LEAD_ID else []
    return [(f"{p['name']}, {region(p['region'])} ({p['customer_id']})", p["customer_id"]) for p in customers()]


def pick_role(role: str):
    choices = demo_accounts(role)
    return (gr.Dropdown(choices=choices, value=None, visible=bool(choices)),
            gr.Textbox(label="Staff ID" if role == STAFF else "Customer ID", value=""), "", "")


def fill_account(role: str, account: str | None):
    # only ever hands out the demo passwords, never a real lead's token
    if not account:
        return gr.skip(), gr.skip()
    if role == STAFF:
        return (account, DEMO_LEAD_TOKEN) if account == DEMO_LEAD_ID else (gr.skip(), gr.skip())
    return account, config.CUSTOMER_PASSWORD


def views(session: dict | None) -> tuple:
    # everything that changes when someone signs in or out
    is_customer = bool(session) and session["role"] == "customer"
    is_staff = bool(session) and session["role"] == "staff"
    if is_customer:
        who = f"Signed in as **{session['name']}**, customer {session['id']}, {region(session['region'])}"
    elif is_staff:
        who = f"Signed in as **{session['id']}**, support staff"
    else:
        who = ""
    return (gr.Column(visible=not session), gr.Column(visible=bool(session)), who,
            gr.Tab(visible=is_customer), gr.Tab(visible=is_staff), gr.Tabs(selected="chat" if is_customer else "queue"),
            customer_card(session["id"]) if is_customer else "", [], [])


def sign_in(role: str, user_id: str, password: str):
    user_id = (user_id or "").strip()
    if not user_id or not password:
        return None, "Enter an ID and password, or pick a demo account.", gr.skip(), *views(None)
    try:
        if role == STAFF:
            # the token stays in server side state, it never goes back to the browser
            lead_id = backend().staff_login(user_id, password)
            session = {"role": "staff", "id": lead_id, "token": password}
        else:
            person = backend().customer_login(user_id, password)
            session = {"role": "customer", "id": person["customer_id"], "name": person["name"],
                       "region": person["region"]}
    except Unauthorized as e:
        return None, str(e), gr.skip(), *views(None)
    except BackendError as e:
        return None, f"Couldn't sign in: {e}", gr.skip(), *views(None)
    return session, "", "", *views(session)


def sign_out():
    return None, "", "", *views(None)


def _customer(session: dict | None) -> str:
    if not session or session.get("role") != "customer":
        raise gr.Error("Please sign in as a customer first.")
    return session["id"]


def _token(session: dict | None) -> str:
    return session["token"] if session and session.get("role") == "staff" else ""


# customer chat

def use_sample(session: dict | None) -> dict:
    return {"text": SAMPLES.get(_customer(session), ""), "files": []}


def show_pending(session: dict | None, value: dict | None, history: list):
    # put the message on screen straight away, the agent can take a while
    _customer(session)
    value = value or {}
    text = (value.get("text") or "").strip()
    files = value.get("files") or []
    if not text:
        raise gr.Error("Tell us what went wrong" + (" along with the photos." if files else "."))
    if len(text) > 2000:
        raise gr.Error("Please keep the message under 2,000 characters.")
    checked = check_photos(files)
    chat = to_chat(history) + [
        user_message(text, [p for p, _ in checked]),
        {"role": "assistant", "content": "Checking your order and our refund policy.",
         "metadata": {"title": "Working on it", "status": "pending"}},
    ]
    return chat, {"text": "", "files": []}, {"text": text, "photos": checked}


def send(session: dict | None, pending: dict | None, history: list):
    cid = _customer(session)
    if not pending:
        return history, to_chat(history)
    checked = pending["photos"]
    item = {"message": pending["text"], "photos": [p for p, _ in checked]}
    try:
        ticket = backend().create(cid, pending["text"], photo_names(checked))
        item["ticket"] = ticket
        item["photos"] = save_photos(ticket["ticket_id"], checked, carry_from=ticket.get("follow_up_of"))
    except BackendError as e:
        item["error"] = f"Sorry, that didn't go through: {e}"
    except Exception:
        log.exception("ticket failed")
        item["error"] = NOT_SENT
    history = [*history, item]
    return history, to_chat(history)


def check_again(session: dict | None, history: list):
    if not session or session.get("role") != "customer":
        return history, to_chat(history)
    for item in history:
        if "ticket" in item and item["ticket"]["status"] == "awaiting_approval":
            try:
                item["ticket"] = backend().get(session["id"], item["ticket"]["ticket_id"])
            except BackendError:
                # someone hit reset demo data and the ticket went with it
                del item["ticket"]
                item["error"] = "This ticket is gone, the demo data was reset."
    return history, to_chat(history)


# staff queue

def load_queue(session: dict | None):
    empty = gr.Dropdown(choices=[], value=None)
    token = _token(session)
    if not token:
        return "", [], empty
    try:
        queue = backend().approvals(token)
    except Unauthorized as e:
        return f"**{e}** Sign out and sign in again.", [], empty
    if not queue:
        return "Nothing waiting. Refunds above Rs 5,000 land here.", [], empty
    rows, choices = [], []
    for t in queue:
        req = t["approval_request"]
        rows.append([t["ticket_id"], req["order_id"], req["customer_id"], f"Rs {req['amount_inr']:,}",
                     req["reason"], len(photos_for(t["ticket_id"]))])
        choices.append((f"{t['ticket_id']}, Rs {req['amount_inr']:,} on order {req['order_id']}", t["ticket_id"]))
    return f"**{len(queue)} waiting for approval**", rows, gr.Dropdown(choices=choices, value=choices[0][1])


def show_review(session: dict | None, ticket_id: str | None):
    token = _token(session)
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
               + (f"{len(photos)} photo(s) attached." if photos else "No photos attached.")
               + ("\n\n#### What the agent did\n" + steps_markdown(t["steps"]) if t.get("steps") else ""))
    return details, photos


def decide(session: dict | None, ticket_id: str | None, decision: str):
    token = _token(session)
    if not token:
        raise gr.Error("Please sign in as support staff first.")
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
    return done, *load_queue(session)


def reset(session: dict | None):
    try:
        backend().reset(_token(session))
    except BackendError as e:
        raise gr.Error(str(e))
    shutil.rmtree(PHOTO_DIR, ignore_errors=True)
    # customer chats in other tabs find out their tickets are gone the next time they refresh
    return "Demo data reset.", *load_queue(session)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="HomeNest Support", analytics_enabled=False) as demo:
        gr.HTML(BRAND, js_on_load=None)
        session = gr.State(None)
        history = gr.State([])
        pending = gr.State(None)

        with gr.Column(visible=True) as login_view:
            with gr.Row(equal_height=False):
                with gr.Column(scale=2, min_width=300, variant="panel"):
                    gr.Markdown("### Sign in")
                    role = gr.Radio([CUSTOMER, STAFF], value=CUSTOMER, label="I am")
                    account = gr.Dropdown(choices=demo_accounts(CUSTOMER), value=None, label="Demo account",
                                          info="Pick one and the ID and password fill in.")
                    user_id = gr.Textbox(label="Customer ID", placeholder="like C002")
                    password = gr.Textbox(label="Password", type="password")
                    login_btn = gr.Button("Sign in", variant="primary")
                    login_note = gr.Markdown()
                with gr.Column(scale=3):
                    gr.Markdown("### Demo accounts and what each order shows")
                    gr.Dataframe(value=guide_rows(), headers=GUIDE_HEADERS, interactive=False, wrap=True,
                                 column_widths=["20%", "9%", "19%", "11%", "41%"])
                    gr.Markdown("Every customer uses the same demo password. Damage refunds need a photo, so "
                                "attach any picture of the item. Refunds above Rs 5,000 wait for a support "
                                "lead: send one as a customer, then sign in as support staff to approve or reject it.",
                                elem_classes="muted")

        with gr.Column(visible=False) as app_view:
            with gr.Row(equal_height=True):
                who = gr.Markdown()
                signout_btn = gr.Button("Sign out", size="sm", scale=0, min_width=110)
            with gr.Tabs() as tabs:
                with gr.Tab("Chat", id="chat", visible=False) as chat_tab:
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=1, min_width=260):
                            card = gr.Markdown()
                            sample_btn = gr.Button("Use a sample message", size="sm")
                            refresh_btn = gr.Button("Refresh status", size="sm")
                            gr.Markdown("If the agent asks you something, just answer in your next message, "
                                        "it's read together with the first one. Each reply shows how the agent "
                                        "handled it. That's for the demo, a real customer wouldn't see it.",
                                        elem_classes="muted")
                        with gr.Column(scale=3):
                            chat = gr.Chatbot(height=560, layout="bubble", feedback_options=None, show_label=False,
                                              elem_id="chat", buttons=["copy"], allow_file_downloads=False,
                                              placeholder="**How can we help?**\n\nTell us what went wrong with "
                                                          "your order. Attach photos if it arrived damaged.")
                            box = gr.MultimodalTextbox(file_types=["image"], file_count="multiple", sources=["upload"],
                                                       placeholder="Describe the problem. Use the clip to attach photos.",
                                                       show_label=False, max_plain_text_length=2000)

                with gr.Tab("Approval queue", id="queue", visible=False) as queue_tab:
                    gr.Markdown("Refunds above Rs 5,000 wait here. The agent has already checked eligibility and the "
                                "amount. You decide whether the money moves.", elem_classes="muted")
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

                with gr.Tab("How it works", id="how"):
                    gr.Markdown("Each message runs through a LangGraph state graph. Models only read and write text. "
                                "Code makes every decision that involves money or someone's data.", elem_classes="muted")
                    gr.Markdown(DIAGRAM)
                    gr.Markdown(HOW_IT_WORKS)

        gr.Markdown(f"All customers, orders and policies are synthetic. Money rules are enforced in code, "
                    f"and every reply is checked against the database before it's sent. "
                    f"[Source on GitHub]({REPO_URL})", elem_id="foot", elem_classes="muted")

        queue_outputs = [queue_note, queue, pick]
        view_outputs = [login_view, app_view, who, chat_tab, queue_tab, tabs, card, chat, history]

        role.change(pick_role, role, [account, user_id, password, login_note])
        account.change(fill_account, [role, account], [user_id, password])
        for trigger in (login_btn.click, password.submit):
            trigger(sign_in, [role, user_id, password], [session, login_note, password, *view_outputs]) \
                .then(load_queue, session, queue_outputs)
        signout_btn.click(sign_out, None, [session, login_note, password, *view_outputs])

        sample_btn.click(use_sample, session, box)
        box.submit(show_pending, [session, box, history], [chat, box, pending], queue=False) \
            .success(send, [session, pending, history], [history, chat])
        # the trash icon only empties the screen, so forget the stored chat too. the tickets stay
        chat.clear(lambda: [], None, history)
        refresh_btn.click(check_again, [session, history], [history, chat], show_progress="minimal")
        chat_tab.select(check_again, [session, history], [history, chat], show_progress="hidden")

        queue_tab.select(load_queue, session, queue_outputs)
        load_btn.click(load_queue, session, queue_outputs)
        pick.change(show_review, [session, pick], [details, photos])
        approve_btn.click(lambda s, tid: decide(s, tid, "approve"), [session, pick], [result, *queue_outputs])
        reject_btn.click(lambda s, tid: decide(s, tid, "reject"), [session, pick], [result, *queue_outputs])
        reset_btn.click(reset, session, [result, *queue_outputs])
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    # building it here means the policy index loads before the first visitor shows up.
    # zerogpu spaces default the queue to one waiting request, which bounces a second visitor, so set it
    build_ui().queue(max_size=20).launch(theme=THEME, css=CSS, footer_links=[], max_file_size="10mb",
                                         allowed_paths=[str(PHOTO_DIR)])
