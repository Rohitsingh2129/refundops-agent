"""Student vs few-shot base model vs teacher, on the held-out test split and the golden set (course 4.1).

Both small models are scored the same way: the log probability each gives every one of the 13 labels
after the prompt, turned into a confidence with a softmax. No sampling, so a rerun gives the same numbers.

    lora/venv/Scripts/python.exe -m lora.evaluate
"""
import json
import time
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora.common import (BASE_MODEL, GOLDEN, LABELS, OUT, TEACHER, TRUST_BAR, TRUSTED, category, messages, read,
                         reports_a_problem)

ROOT = Path(__file__).parent.parent
THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.95)


def few_shot(train: list[dict]) -> list[dict]:
    # one worked example per label, the first of each in the training split
    shots = []
    for label in LABELS:
        r = next(x for x in train if x["label"] == label)
        shots += [{"role": "user", "content": f"<customer_message>\n{r['message']}\n</customer_message>"},
                  {"role": "assistant", "content": label}]
    return shots


class Scorer:
    def __init__(self, model, tok, shots: list[dict] = ()):
        self.model, self.tok, self.shots = model, tok, list(shots)
        self.label_ids = [tok(label + "<|im_end|>", add_special_tokens=False).input_ids for label in LABELS]

    @torch.no_grad()
    def __call__(self, text: str) -> tuple[str, float, float]:
        system, user = messages(text)
        prompt_text = self.tok.apply_chat_template([system, *self.shots, user], add_generation_prompt=True, tokenize=False)
        prompt = self.tok(prompt_text, add_special_tokens=False).input_ids
        seqs = [prompt + ids for ids in self.label_ids]
        width = max(map(len, seqs))
        pad = self.tok.pad_token_id
        # padded on the left so every label ends at the last position. then the model only has to hand back
        # logits for the last few positions: all of them over a 152k vocab was 8 GB and ran out of memory
        ids = torch.tensor([[pad] * (width - len(s)) + s for s in seqs], device=self.model.device)
        mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs], device=self.model.device)
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        keep = max(map(len, self.label_ids)) + 1
        logp = self.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                          logits_to_keep=keep).logits.float().log_softmax(-1)
        # the logits at position p predict the token at p + 1, and index k in the kept window is position width - keep + k
        scores = torch.stack([sum(logp[i, keep - len(label) + j - 1, t] for j, t in enumerate(label))
                              for i, label in enumerate(self.label_ids)])
        probs = scores.softmax(0)
        best = int(probs.argmax())
        # the softmax compares the 13 labels with each other, that's the confidence the app uses.
        # exp(score) is the plain chance of that label on its own, kept to see how sure the model was overall
        return LABELS[best], float(probs[best]), float(scores[best].exp())


def predict(scorer: Scorer, rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        start = time.perf_counter()
        label, conf, seq = scorer(r["message"])
        out.append({**r, "pred": label, "conf": conf, "seq_prob": seq, "ms": (time.perf_counter() - start) * 1000})
    return out


def macro_f1(results: list[dict]) -> float:
    f1s = []
    for label in LABELS:
        tp = sum(r["pred"] == label and r["label"] == label for r in results)
        fp = sum(r["pred"] == label and r["label"] != label for r in results)
        fn = sum(r["pred"] != label and r["label"] == label for r in results)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1s) / len(f1s)


def split_report(results: list[dict]) -> dict:
    n = len(results)
    wrong = Counter((r["label"], r["pred"]) for r in results if r["pred"] != r["label"])
    return {
        "n": n,
        "accuracy": round(sum(r["pred"] == r["label"] for r in results) / n, 3),
        "macro_f1": round(macro_f1(results), 3),
        "category_accuracy": round(sum(category(r["pred"]) == category(r["label"]) for r in results) / n, 3),
        "ms_per_message": round(sum(r["ms"] for r in results) / n),
        "top_mistakes": [f"{a} -> {b} x{c}" for (a, b), c in wrong.most_common(5)],
    }


def coverage(results: list[dict], key: str = "conf") -> dict:
    # if only answers at or above the bar were trusted: how many get through and how many of those are right
    table = {}
    for bar in THRESHOLDS:
        kept = [r for r in results if r[key] >= bar]
        table[str(bar)] = {"coverage": round(len(kept) / len(results), 3),
                           "accuracy": round(sum(r["pred"] == r["label"] for r in kept) / max(len(kept), 1), 3)}
    return table


def routed(results: list[dict], golden: bool = False) -> dict:
    # what the app would actually hand the student: a trusted label at or above the bar
    taken = [r for r in results if r["pred"] in TRUSTED and r["conf"] >= TRUST_BAR and not reports_a_problem(r["message"])]
    right = [r for r in taken if (r["category"] == "other" if golden else r["pred"] == r["label"])]
    return {"taken": len(taken), "of": len(results), "right": len(right),
            "wrong": [f"{r.get('id')} {r['message'][:60]} -> {r['pred']}" for r in taken if r not in right]}


def golden_report(results: list[dict]) -> dict:
    n = len(results)
    return {"n": n, "category_accuracy": round(sum(category(r["pred"]) == r["category"] for r in results) / n, 3),
            "misses": [f"{r['id']} {r['category']} -> {r['pred']}" for r in results if category(r["pred"]) != r["category"]]}


def main() -> None:
    torch.manual_seed(7)
    train, val, test = read("train"), read("val"), read("test")
    golden = [{**g, "label": None} for g in map(json.loads, GOLDEN.open(encoding="utf-8"))]
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).to("cuda").eval()

    report = {"base_few_shot": {}, "student": {}}
    scorer = Scorer(base, tok, few_shot(train))
    report["base_few_shot"]["test"] = split_report(predict(scorer, test))
    report["base_few_shot"]["golden"] = golden_report(predict(scorer, golden))

    student = PeftModel.from_pretrained(base, str(OUT / "adapter")).eval()
    scorer = Scorer(student, tok)
    val_results = predict(scorer, val)
    test_results = predict(scorer, test)
    golden_results = predict(scorer, golden)
    report["student"]["test"] = split_report(test_results)
    report["student"]["golden"] = golden_report(golden_results)
    report["student"]["routed_to_student"] = {"val": routed(val_results), "test": routed(test_results),
                                              "golden": routed(golden_results, golden=True)}
    report["student"]["confidence_val"] = coverage(val_results)
    report["student"]["confidence_test"] = coverage(test_results)
    report["student"]["recall_by_label_test"] = {
        label: round(sum(r["pred"] == label for r in test_results if r["label"] == label)
                     / max(sum(r["label"] == label for r in test_results), 1), 3) for label in LABELS}

    if TEACHER.exists():
        teacher = json.loads(TEACHER.read_text(encoding="utf-8"))
        report["teacher"] = {"golden": golden_report(teacher["results"]), "seconds_per_message": teacher["seconds"],
                             "test": "100% by construction, the split only keeps messages the teacher agreed with"}
    (ROOT / "lora" / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
