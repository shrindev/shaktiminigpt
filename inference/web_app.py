"""Lightweight offline local web chat UI for Shakti Mini GPT (zero external CDNs)."""

import argparse
import json
import threading
import webbrowser
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference.chat_cli import load_engine, generate_reply


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Shakti Mini GPT — Tactical Martial Arts & Fitness Goddess AI</title>
<style>
  :root {
    --bg: #0c0b0e;
    --panel: #15131a;
    --panel2: #1d1a24;
    --border: #2f283a;
    --gold: #e6b84c;
    --gold-soft: #f5d682;
    --text: #f3eff8;
    --muted: #a69db8;
    --user-bg: #241e30;
    --bot-bg: #18151f;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: radial-gradient(circle at top, #1d1726 0%, var(--bg) 60%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }
  header {
    padding: 16px 22px;
    border-bottom: 1px solid var(--border);
    background: rgba(21, 19, 26, 0.92);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .brand h1 {
    margin: 0;
    font-size: 1.15rem;
    color: var(--gold);
    letter-spacing: 0.4px;
  }
  .brand p {
    margin: 2px 0 0;
    font-size: 0.8rem;
    color: var(--muted);
  }
  .badge {
    font-size: 0.76rem;
    color: var(--gold-soft);
    border: 1px solid rgba(230, 184, 76, 0.4);
    background: rgba(230, 184, 76, 0.08);
    padding: 6px 10px;
    border-radius: 999px;
    white-space: nowrap;
  }
  main {
    flex: 1;
    max-width: 840px;
    width: 100%;
    margin: 0 auto;
    padding: 18px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  #chat {
    flex: 1;
    min-height: 420px;
    max-height: 68vh;
    overflow-y: auto;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .msg {
    max-width: 84%;
    padding: 12px 14px;
    border-radius: 12px;
    line-height: 1.5;
    font-size: 0.95rem;
    white-space: pre-wrap;
  }
  .msg.user {
    align-self: flex-end;
    background: var(--user-bg);
    border: 1px solid #3c3152;
  }
  .msg.bot {
    align-self: flex-start;
    background: var(--bot-bg);
    border: 1px solid rgba(230, 184, 76, 0.35);
  }
  .msg .role {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    margin-bottom: 5px;
    color: var(--gold);
    font-weight: 700;
  }
  .msg.user .role { color: var(--muted); }
  .meta {
    font-size: 0.72rem;
    color: var(--muted);
    margin-top: 6px;
  }
  .chips {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .chip {
    background: var(--panel2);
    border: 1px solid var(--border);
    color: var(--gold-soft);
    padding: 6px 11px;
    border-radius: 999px;
    font-size: 0.8rem;
    cursor: pointer;
  }
  .chip:hover { border-color: var(--gold); }
  form {
    display: flex;
    gap: 10px;
  }
  input[type="text"] {
    flex: 1;
    padding: 13px 15px;
    border-radius: 12px;
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--text);
    font-size: 0.96rem;
    outline: none;
  }
  input[type="text"]:focus { border-color: var(--gold); }
  button.send {
    padding: 0 22px;
    border-radius: 12px;
    border: none;
    background: linear-gradient(135deg, #d4a134, #f2cb6b);
    color: #151218;
    font-weight: 700;
    cursor: pointer;
    font-size: 0.95rem;
  }
  button.send:disabled { opacity: 0.55; cursor: not-allowed; }
  footer {
    text-align: center;
    font-size: 0.75rem;
    color: var(--muted);
    padding: 8px 16px 14px;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>Shakti Mini GPT</h1>
    <p>Tactical Martial Arts &amp; Physical Fitness Goddess AI — 100% Offline Local CPU</p>
  </div>
  <div class="badge" id="modelBadge">Loading model...</div>
</header>

<main>
  <div class="chips">
    <button class="chip" type="button" onclick="usePrompt('How do I set up a proper orthodox fighting stance?')">Orthodox Stance</button>
    <button class="chip" type="button" onclick="usePrompt('How do I throw a crisp, fast jab?')">Boxing Jab</button>
    <button class="chip" type="button" onclick="usePrompt('Someone grabs my wrist tightly. How do I break free?')">Wrist Grab Escape</button>
    <button class="chip" type="button" onclick="usePrompt('I felt wheezing and chest tightness mid-workout. Should I push through?')">Asthma Safety</button>
  </div>

  <div id="chat">
    <div class="msg bot">
      <div class="role">Shakti Goddess</div>
      <div>Stand tall, warrior. Ask me about stance, footwork, boxing, Muay Thai, self-defence escapes, bodyweight strength, recovery, or injury-stop rules.</div>
    </div>
  </div>

  <form id="chatForm">
    <input id="promptInput" type="text" placeholder="Ask your tactical martial arts & fitness question..." autocomplete="off" required />
    <button class="send" id="sendBtn" type="submit">Send</button>
  </form>
</main>

<footer>Running completely offline on your local PC · Stop immediately on sharp joint pain, chest pain, dizziness, or wheezing.</footer>

<script>
const chat = document.getElementById("chat");
const form = document.getElementById("chatForm");
const input = document.getElementById("promptInput");
const sendBtn = document.getElementById("sendBtn");
const badge = document.getElementById("modelBadge");

fetch("/api/health").then(r => r.json()).then(d => {
  badge.textContent = d.config + " · " + (d.params / 1e6).toFixed(2) + "M params · " + d.stage.toUpperCase();
}).catch(() => { badge.textContent = "Offline"; });

function usePrompt(text) {
  input.value = text;
  input.focus();
}

function appendMsg(role, text, meta) {
  const div = document.createElement("div");
  div.className = "msg " + (role === "user" ? "user" : "bot");
  const r = document.createElement("div");
  r.className = "role";
  r.textContent = role === "user" ? "You" : "Shakti Goddess";
  const body = document.createElement("div");
  body.textContent = text;
  div.appendChild(r);
  div.appendChild(body);
  if (meta) {
    const m = document.createElement("div");
    m.className = "meta";
    m.textContent = meta;
    div.appendChild(m);
  }
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const prompt = input.value.trim();
  if (!prompt) return;
  appendMsg("user", prompt);
  input.value = "";
  sendBtn.disabled = true;
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, max_new_tokens: 120, temperature: 0.65 })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Request failed");
    appendMsg("bot", data.reply, data.tokens + " tokens · " + Math.round(data.latency_ms) + " ms");
  } catch (err) {
    appendMsg("bot", "Error: " + err.message);
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
});
</script>
</body>
</html>
"""


def make_handler(model, tokenizer, cfg, device, stage):
    n_params = model.count_parameters()

    class ShaktiHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Clean concise logging
            sys.stdout.write("[WebApp] " + (format % args) + "\n")
            sys.stdout.flush()

        def _send_json(self, code: int, payload: dict) -> None:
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
                    "model": "Shakti Mini GPT",
                    "config": cfg.name,
                    "stage": stage,
                    "params": n_params,
                    "device": str(device),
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
                max_new_tokens = min(max(int(body.get("max_new_tokens", 120)), 8), cfg.max_seq_len)
                temperature = float(body.get("temperature", 0.65))
                reply, n_tok, latency_ms = generate_reply(
                    model, tokenizer, device, prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
                self._send_json(200, {
                    "reply": reply,
                    "tokens": n_tok,
                    "latency_ms": round(latency_ms, 1),
                    "model": "Shakti Mini GPT",
                    "config": cfg.name,
                    "stage": stage,
                    "params": n_params,
                })
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return ShaktiHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline local web chat UI for Shakti Mini GPT.")
    parser.add_argument("--checkpoint", default="checkpoints/dpo_mini.pt")
    parser.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--open-browser", action="store_true", help="Open browser once server is ready")
    args = parser.parse_args()

    model, tokenizer, cfg, device, stage = load_engine(args.checkpoint, args.tokenizer, args.device)
    handler = make_handler(model, tokenizer, cfg, device, stage)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}"
    print(f"Shakti Mini GPT Web UI running at {url} (config={cfg.name}, stage={stage})", flush=True)
    if args.open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Shakti Mini GPT Web UI...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
