"""Trains the intake student: a LoRA adapter on Qwen2.5-0.5B-Instruct (course 2.2 and 4.1).

Plain LoRA in bf16, not QLoRA. The 0.5B model is about 1 GB in bf16 and fits the 8 GB laptop GPU with
room to spare, so 4 bit quantisation would only cost accuracy to fix a memory problem we don't have.

    lora/venv/Scripts/python.exe -m lora.train
"""
import hashlib
import json
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from lora.common import BASE_MODEL, DATA, OUT, messages, read


def as_chat(rows: list[dict]) -> Dataset:
    # prompt and completion kept apart, so the loss is only on the label and not on the prompt
    return Dataset.from_list([{"prompt": messages(r["message"]),
                               "completion": [{"role": "assistant", "content": r["label"]}]} for r in rows])


def main() -> None:
    torch.manual_seed(7)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    args = SFTConfig(
        output_dir=str(OUT / "run"), num_train_epochs=3, learning_rate=2e-4, lr_scheduler_type="cosine",
        warmup_steps=10, per_device_train_batch_size=16, per_device_eval_batch_size=16, bf16=True,
        max_length=512, logging_steps=10, eval_strategy="epoch", save_strategy="no", report_to="none", seed=7,
    )
    trainer = SFTTrainer(model=model, args=args, train_dataset=as_chat(read("train")),
                         eval_dataset=as_chat(read("val")), processing_class=tok, peft_config=lora)
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())

    start = time.time()
    trainer.train()
    minutes = round((time.time() - start) / 60, 1)
    trainer.save_model(str(OUT / "adapter"))

    card = json.loads((DATA / "card.json").read_text(encoding="utf-8"))
    log = {"base": BASE_MODEL, "minutes": minutes, "gpu": torch.cuda.get_device_name(0),
           "trainable_params": trainable, "total_params": total,
           "dataset_sha256": {k: v["sha256"] for k, v in card["files"].items()},
           "settings": {"r": 16, "alpha": 32, "dropout": 0.05, "epochs": 3, "lr": 2e-4, "batch": 16},
           "history": [h for h in trainer.state.log_history if "loss" in h or "eval_loss" in h]}
    (OUT / "adapter" / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    sha = hashlib.sha256((OUT / "adapter" / "adapter_model.safetensors").read_bytes()).hexdigest()
    print(json.dumps({"minutes": minutes, "trainable": trainable, "total": total, "adapter_sha256": sha}, indent=2))


if __name__ == "__main__":
    main()
