"""Runs the teacher (the app's real intake) on the golden messages, for the comparison in lora.evaluate.

Runs in the app's venv, not the training one.

    python -m lora.teacher_golden
"""
import json
import time

from app import config
from app.agents.intake import run_intake
from lora.common import GOLDEN, TEACHER, label_of


def main() -> None:
    results, total = [], 0.0
    for line in GOLDEN.open(encoding="utf-8"):
        g = json.loads(line)
        start = time.perf_counter()
        case = run_intake(g["message"]).model_dump()
        total += time.perf_counter() - start
        results.append({"id": g["id"], "category": g["category"], "pred": label_of(case)})
    TEACHER.parent.mkdir(parents=True, exist_ok=True)
    TEACHER.write_text(json.dumps({"model": config.FAST_MODEL, "seconds": round(total / len(results), 2),
                                   "results": results}, indent=2), encoding="utf-8")
    print(f"{config.FAST_MODEL}: {round(total / len(results), 2)} s per message")


if __name__ == "__main__":
    main()
