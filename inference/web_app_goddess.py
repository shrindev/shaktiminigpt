"""Offline local web chat UI for Fine-Tuned Shakti Goddess AI (Qwen2.5-0.5B)."""

import argparse
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "You are Shakti Goddess AI, a calm, sharp, protective Tactical Martial Arts, "
    "Street Self-Defence, and Fitness Coach. Give clear, practical, fluent, "
    "safety-first answers in 2 to 5 concise sentences."
)

# Reuse the sleek black-and-gold HTML UI from inference/web_app.py
_BASE_WEB = Path(__file__).resolve().parent / "web_app.py"


def _load_html() -> str:
    text = _BASE_WEB.read_text(encoding="utf-8")
    start = text.index('HTML_PAGE = """') + len('HTML_PAGE = """')
    end = text.index('"""\n', start)
    html = text[start:end]
    html = html.replace(
        "Shakti Mini GPT — Tactical Martial Arts & Fitness Goddess AI",
        "Shakti Goddess AI (v0.2 Fine-Tuned) — Tactical Martial Arts & Fitness Coach",
    )
    html = html.replace("Shakti Mini GPT", "Shakti Goddess AI v0.2")
    return html


HTML_PAGE = _load_html()


def load_goddess_model(model_dir: str, device_pref: str = "cpu"):
    path = Path(model_dir)
    if not path.exists():
        raise FileNotFoundError(f"Fine-tuned model folder not found: {path}")

    if device_pref == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device_pref == "cuda" and torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading fine-tuned Shakti Goddess AI from {path} on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(path),
        torch_dtype=dtype,
        local_files_only=True,
    )
    model.to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    return model, tokenizer, device, n_params


@torch.no_grad()
def generate_goddess_reply(model, tokenizer, device: str, prompt: str, max_new_tokens: int = 180, temperature: float = 0.6):
    t0 = time.perf_counter()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(device)

    do_sample = temperature > 0.05
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        repetition_penalty=1.12,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if do_sample:
        gen_kwargs["temperature"] = max(0.1, min(temperature, 1.2))
        gen_kwargs["top_p"] = 0.9

    output_ids = model.generate(**inputs, **gen_kwargs)
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return reply, int(len(new_tokens)), latency_ms


def make_handler(model, tokenizer, device: str, n_params: int):
    class GoddessHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, code: int, payload: dict):
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/api/health":
                self._send_json(200, {
                    "status": "ok",
                    "model": "Shakti Goddess AI (Qwen2.5-0.5B)",
                    "config": "qwen2.5-0.5b-lora-merged",
                    "stage": "finetuned-v0.2",
                    "params": n_params,
                    "device": device,
                })
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self):
            if self.path != "/api/chat":
                self._send_json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    self._send_json(400, {"error": "Empty prompt"})
                    return
                max_new_tokens = min(max(int(body.get("max_new_tokens", 180)), 16), 320)
                temperature = float(body.get("temperature", 0.6))
                reply, n_tok, latency_ms = generate_goddess_reply(
                    model, tokenizer, device, prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
                self._send_json(200, {
                    "reply": reply,
                    "tokens": n_tok,
                    "latency_ms": round(latency_ms, 1),
                    "model": "Shakti Goddess AI (Qwen2.5-0.5B)",
                    "config": "qwen2.5-0.5b-lora-merged",
                    "stage": "finetuned-v0.2",
                    "params": n_params,
                })
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return GoddessHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline local web chat UI for Fine-Tuned Shakti Goddess AI.")
    parser.add_argument("--model-dir", default="checkpoints/goddess_qwen25_05b")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--open-browser", action="store_true", help="Open browser once server is ready")
    args = parser.parse_args()

    model, tokenizer, device, n_params = load_goddess_model(args.model_dir, args.device)
    handler = make_handler(model, tokenizer, device, n_params)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}"
    print(f"Shakti Goddess AI v0.2 Web UI running at {url} ({n_params/1e6:.1f}M params on {device})", flush=True)
    if args.open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Shakti Goddess AI Web UI...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
