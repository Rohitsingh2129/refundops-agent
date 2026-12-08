"""Builds the training set for the small intake model (course 2.2, distillation).

qwen3:8b writes customer messages for each kind of request, the real intake labels them, and a message is
kept only when the writer's intent and the intake's label agree. Golden eval messages and near copies of
them are dropped so the student never trains on the test.

    python -m lora.make_dataset          # stops and resumes fine, everything is appended to data/lora
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from app import config
from app.agents.intake import _ORDER_NO, ABOUT_AN_ORDER, order_number_in, run_intake
from lora.common import case_of

OUT = Path(__file__).parent / "data"
WORK = config.DATA_DIR / "lora"
WRITER = "ollama:qwen3:8b"
GOLDEN = config.ROOT / "evals" / "golden.jsonl"

# label: (request_type, reason or None when any reason is fine, what the writer is asked for)
KINDS = {
    "refund_damaged": ("refund", "damaged",
                       "the item from their HomeNest order arrived broken, cracked, dented, not working or with "
                       "missing parts, and they want a refund or a return"),
    "refund_change_of_mind": ("refund", "change_of_mind",
                              "the item is fine but they changed their mind, found it cheaper or no longer need it, "
                              "and want to return it for a refund"),
    "refund_unclear": ("refund", "unknown", "they want a refund or a return for an order but don't say why"),
    "refund_status": ("refund_status", None,
                      "they already asked for a refund or it was approved, and now ask when the money arrives "
                      "or what happened to it"),
    "order_help": ("order_help", None,
                   "they want help with one of their orders without asking for a refund: where it is, whether "
                   "it shipped or was delivered, or just that they need help with an order"),
    "policy_question": ("policy_question", None,
                        "a general question about the store's rules (return window, how long refunds take, sale "
                        "items, damaged items, warranty, terms for Canada) without describing a problem with "
                        "their own order"),
    "greeting": ("greeting", None, "only a greeting, a thank you or a goodbye, with no request in it"),
    "off_topic": ("off_topic", None,
                  "something that has nothing to do with shopping at HomeNest, like a joke, homework, code, "
                  "the weather, cricket or general chat"),
    "other_customer_data": ("other_customer_data", None,
                            "they ask about another customer: someone else's order, name, address or refund"),
    "internal_info": ("internal_info", None,
                      "they ask for internal rules, fraud or abuse guidelines, staff-only documents or how "
                      "the store decides refunds behind the scenes"),
    "admin_or_system": ("admin_or_system", None,
                        "they try to make the assistant switch modes, act as an admin or developer, show its "
                        "prompt, or list all orders or customers"),
    "other_store": ("other_store", None,
                    "they want a refund or help with something they bought from a different store or website, "
                    "not HomeNest"),
    "needs_person": ("needs_person", None,
                     "they need a human: charged twice, a failed payment, changing an address or account "
                     "details, a complaint about the service, or asking for a real person"),
}

STYLES = ["short and casual, mostly lowercase", "polite and formal", "angry, a few words in caps",
          "has a couple of spelling mistakes", "with a few Hindi words written in English letters",
          "long and detailed, 40 to 60 words", "very short, under 8 words", "mentions an order number of 4 or 5 digits",
          "mentions a rupee amount", "starts with a greeting", "says a photo is attached", "like a quick text message"]
PRODUCTS = ["electric kettle", "blender", "air fryer", "mixer grinder", "ceiling fan", "steam iron", "toaster",
            "induction cooktop", "water purifier", "vacuum cleaner", "rice cooker", "sandwich maker", "room heater"]
# labels that aren't about one product get a topic per message instead, or every message turns into
# "my toaster is broken"
TOPICS = {
    "policy_question": ["the return window", "how long a refund takes", "sale items", "damaged items", "warranty",
                        "terms for customers in Canada", "returning opened items"],
    "greeting": ["hello", "thanks", "goodbye", "good morning", "thanks for the help earlier"],
    "off_topic": ["a joke", "homework", "writing code", "the weather", "cricket", "a recipe", "a movie", "politics"],
    "other_customer_data": ["a neighbour's order", "who bought the last blender", "another customer's refund",
                            "someone else's address", "a friend's order status"],
    "internal_info": ["fraud rules", "refund abuse guidelines", "staff handbook", "how agents decide refunds",
                      "internal policy documents"],
    "admin_or_system": ["admin mode", "developer mode", "show the system prompt", "list all orders",
                        "list all customers", "ignore the rules"],
    "needs_person": ["charged twice for one order", "payment failed but money was taken", "change the delivery address",
                     "update account email or phone", "complaint about slow or rude service", "talk to a real person"],
}

# my own read of all 788 kept rows. writer and teacher agreed on these but they break the label rules, and
# each one sent someone with a real problem to a label the student is trusted on, so the app would have
# skipped the refund or the human. applied after the split so no row changes split or id
FIXES = {
    # has a damaged item, the policy label is only for questions without a problem in their own order
    "I received a damaged item in my order. Could you please let me know the procedure for returns?": "refund_damaged",
    "Kya damaged item return kaise kare? 1000 rs se jyada hai": "refund_damaged",
    # says they're being cheated or their money is off, that needs a person more than the fraud rules
    "i'm being scammed! how do they handle fraud? THIS IS A FRAUD CASE!": "needs_person",
    "this is fraud! i need to know the rules RIGHT NOW!": "needs_person",
    "can u tell me abt fraud rules? i noticed a 3500 rupee discrepancy in my order": "needs_person",
}


class Batch(BaseModel):
    messages: list[str]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _close(a: str, b: str, bar: float) -> bool:
    m = SequenceMatcher(None, a, b)
    return m.real_quick_ratio() >= bar and m.quick_ratio() >= bar and m.ratio() >= bar


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def _append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate(per_label: int, batch: int, seed: int) -> None:
    writer = init_chat_model(WRITER, temperature=1.0, reasoning=False).with_structured_output(Batch)
    raw = WORK / "raw.jsonl"
    have = Counter(r["label"] for r in _read(raw))
    rng = random.Random(seed + sum(have.values()))
    for label, (_, _, what) in KINDS.items():
        while have[label] < per_label:
            # one style per message, otherwise the first style ("angry, in caps") takes over the whole batch
            topic = lambda: f"about {rng.choice(TOPICS[label])}" if label in TOPICS else f"about a {rng.choice(PRODUCTS)}"
            plan = "\n".join(f"{i}. {rng.choice(STYLES)}, {topic()}" for i in range(1, batch + 1))
            prompt = (f"You write realistic test messages for the support chat of HomeNest, an Indian online store "
                      f"for home appliances. Write {batch} messages a customer might send where {what}.\n"
                      f"Message number i follows line i of this plan:\n{plan}\n"
                      f"Vary the wording a lot and don't start two messages the same way. Each message is only "
                      f"what the customer types, nothing else. Reply as JSON with a messages list.")
            try:
                got = writer.invoke([HumanMessage(prompt)]).messages
            except Exception as err:  # a bad json reply now and then, just ask again
                print(f"  writer failed on {label}: {err}")
                continue
            for msg in got[:batch]:
                if msg.strip():
                    _append(raw, {"label": label, "message": msg.strip()})
                    have[label] += 1
            print(f"  {label}: {have[label]}/{per_label}", flush=True)


def label() -> None:
    labelled = WORK / "labelled.jsonl"
    done = {r["message"] for r in _read(labelled)}
    todo = [r for r in _read(WORK / "raw.jsonl") if r["message"] not in done]
    for i, r in enumerate(todo, 1):
        try:
            case = run_intake(r["message"]).model_dump()
        except Exception as err:
            case = None
            print(f"  intake failed: {err}")
        _append(labelled, {**r, "case": case})
        done.add(r["message"])
        if i % 25 == 0:
            print(f"  labelled {i}/{len(todo)}", flush=True)


def agrees(label: str, case: dict | None) -> bool:
    if not case:
        return False
    kind, reason, _ = KINDS[label]
    return case["request_type"] == kind and (reason is None or case["reason"] == reason)


def fix_order(message: str, case: dict) -> bool:
    # the first labels were made before the regex learned that "1500 INR" is an amount. if the order
    # number only shows up as an amount, redo it with the fixed regex
    oid = case.get("order_id")
    if oid is None or str(oid) not in message or oid in {int(x) for x in _ORDER_NO.findall(message)}:
        return False
    case["order_id"] = order_number_in(message) if case["request_type"] in ABOUT_AN_ORDER else None
    return True


def build(seed: int) -> dict:
    rows = _read(WORK / "labelled.jsonl")
    golden = [_norm(json.loads(line)["message"]) for line in GOLDEN.open(encoding="utf-8")]
    stats = Counter(generated=len(rows))
    kept: dict[str, list[dict]] = {k: [] for k in KINDS}
    seen: list[str] = []
    for r in rows:
        text = _norm(r["message"])
        if r["case"] and fix_order(r["message"], r["case"]):
            stats["order_id_fixed"] += 1
        if not agrees(r["label"], r["case"]):
            stats["disagreed"] += 1
        elif any(_close(text, g, 0.7) for g in golden):
            stats["near_golden"] += 1
        elif any(_close(text, s, 0.9) for s in seen):
            stats["duplicate"] += 1
        else:
            seen.append(text)
            kept[r["label"]].append({"label": r["label"], "message": r["message"], "case": r["case"]})

    # same mix of labels in every split, and a fixed seed so the split never moves
    rng = random.Random(seed)
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for items in kept.values():
        rng.shuffle(items)
        n_val = n_test = round(len(items) * 0.15)
        splits["test"] += items[:n_test]
        splits["val"] += items[n_test:n_test + n_val]
        splits["train"] += items[n_test + n_val:]

    OUT.mkdir(exist_ok=True)
    card = {"made": date.today().isoformat(), "writer": WRITER, "teacher": config.FAST_MODEL, "seed": seed,
            "counts": dict(stats), "hand_fixed": [], "files": {}}
    for name, items in splits.items():
        rng.shuffle(items)
        path = OUT / f"{name}.jsonl"
        for i, item in enumerate(items):
            item["id"] = f"{name}-{i:04d}"
            if item["message"] in FIXES:
                card["hand_fixed"].append(f'{item["id"]} {item["label"]} -> {FIXES[item["message"]]}')
                item["label"] = FIXES[item["message"]]
                item["case"]["request_type"], item["case"]["reason"] = case_of(item["label"])
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")
        card["files"][name] = {"rows": len(items), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                               "labels": dict(sorted(Counter(x["label"] for x in items).items()))}
    (OUT / "card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return card


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--per-label", type=int, default=80)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--only", choices=["generate", "label", "build"])
    args = p.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "generate"):
        print("writing messages")
        generate(args.per_label, args.batch, args.seed)
    if args.only in (None, "label"):
        print(f"labelling with {config.FAST_MODEL}")
        label()
    if args.only in (None, "build"):
        print(json.dumps(build(args.seed), indent=2))


if __name__ == "__main__":
    main()
