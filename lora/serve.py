"""Serves the intake student on localhost for the app's optional fast path (course 4.1).

Ollama's importer takes Qwen3, Llama and Gemma safetensors but not Qwen2, and going through GGUF needs
llama.cpp's converter. So the student stays in transformers and scores the labels exactly the way
lora.evaluate measured it, which keeps its confidence meaning the same thing in the app as in the results.

    lora/venv/Scripts/python.exe -m lora.serve          POST http://127.0.0.1:8765/classify {"text": "..."}
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora.common import BASE_MODEL, OUT
from lora.evaluate import Scorer

PORT = 8765
MAX_CHARS = 4000


def load() -> Scorer:
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).to("cuda")
    # folding the adapter into the weights makes each call a bit quicker, same answers
    model = PeftModel.from_pretrained(base, str(OUT / "adapter")).merge_and_unload().eval()
    return Scorer(model, tok)


def main() -> None:
    scorer, gpu = load(), threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/classify":
                return self.send_error(404)
            size = int(self.headers.get("Content-Length", 0))
            if size > MAX_CHARS * 4:
                return self.send_error(413)
            text = str(json.loads(self.rfile.read(size) or b"{}").get("text", ""))[:MAX_CHARS]
            start = time.perf_counter()
            with gpu:  # one forward pass at a time on the gpu
                label, conf, _ = scorer(text)
            body = json.dumps({"label": label, "confidence": round(conf, 4),
                               "ms": round((time.perf_counter() - start) * 1000, 1)}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    # localhost only, nothing outside this machine should reach it
    print(f"student listening on 127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
