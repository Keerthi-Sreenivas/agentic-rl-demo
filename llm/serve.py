"""
The chat app server. Loads Qwen2.5-0.5B-Instruct once, with the GRPO-trained adapter on top.
"untrained" = the same model with the adapter switched off, so both answers come from one copy in memory.

    .venv/bin/python serve.py            then open http://127.0.0.1:8777

Only listens on this computer (127.0.0.1).
"""
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import TextIteratorStreamer

from agent import (ADAPTER_DIR, ANSWER_RE, CALC_RE, MAX_TURNS, STOP_STRINGS, SYSTEM_PROMPT,
                   calculator, load_model, parse_number, score)

HOST, PORT = "127.0.0.1", int(os.environ.get("PORT", "8777"))
HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")

print("loading model...", flush=True)
HAS_ADAPTER = os.path.exists(os.path.join(HERE, ADAPTER_DIR, "adapter_config.json"))
MODEL, TOK = load_model(adapter=os.path.join(HERE, ADAPTER_DIR) if HAS_ADAPTER else None)
GPU = threading.Lock()
print(f"ready. trained adapter loaded: {HAS_ADAPTER}", flush=True)

QUESTION_RE = re.compile(r"(-?\d[\d,]*)\s*([+\-*x×/])\s*(-?\d[\d,]*)")


def true_answer(text):
    m = QUESTION_RE.search(text)
    if not m:
        return None
    a, op, b = int(m.group(1).replace(",", "")), m.group(2), int(m.group(3).replace(",", ""))
    return {"+": a + b, "-": a - b, "*": a * b, "x": a * b, "×": a * b, "/": a / b if b else None}[op]


def stream_turn(conv, use_adapter, temperature):
    """Generate one assistant turn, yielding text pieces as they arrive."""
    prompt = TOK.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    enc = TOK(prompt, return_tensors="pt").to(MODEL.device)
    streamer = TextIteratorStreamer(TOK, skip_prompt=True, skip_special_tokens=True)
    kw = dict(**enc, max_new_tokens=160, streamer=streamer, stop_strings=STOP_STRINGS, tokenizer=TOK,
              pad_token_id=TOK.pad_token_id, do_sample=temperature > 0)
    if temperature > 0:
        kw.update(temperature=temperature, top_p=1.0, top_k=0)
    else:
        kw.update(temperature=None, top_p=None, top_k=None)

    def run():
        with torch.no_grad():
            if HAS_ADAPTER and not use_adapter:
                with MODEL.disable_adapter():
                    MODEL.generate(**kw)
            else:
                MODEL.generate(**kw)

    th = threading.Thread(target=run)
    th.start()
    for piece in streamer:
        yield piece
    th.join()


def chat_events(history, which, temperature):
    """The agent loop from agent.py, streamed as events for the browser."""
    use_adapter = which == "trained"
    conv = [{"role": "system", "content": SYSTEM_PROMPT}] + history
    question = history[-1]["content"]
    t0, tool_calls, final, all_text = time.time(), 0, None, ""
    for turn in range(MAX_TURNS):
        yield {"type": "turn", "turn": turn + 1}
        text = ""
        for piece in stream_turn(conv, use_adapter, temperature):
            text += piece
            yield {"type": "token", "text": piece}
        all_text += text
        conv.append({"role": "assistant", "content": text})
        calc, ans = CALC_RE.search(text), ANSWER_RE.search(text)
        if calc and (not ans or calc.start() < ans.start()):
            result = calculator(calc.group(1))
            tool_calls += 1
            yield {"type": "tool", "expr": calc.group(1).strip(), "result": result}
            conv.append({"role": "tool", "content": result})
            continue
        final = ans.group(1).strip() if ans else None
        break
    truth = true_answer(question)
    info = {"type": "done", "secs": round(time.time() - t0, 1), "tool_calls": tool_calls,
            "final": final, "used_answer_tag": final is not None, "history_text": all_text}
    if truth is not None:
        reward, correct = score(final, truth, tool_calls)
        nums = [parse_number(n) for n in re.findall(r"-?\d[\d,]*\.?\d*", final if final is not None else all_text)]
        mentioned = any(n is not None and abs(n - truth) < 1e-6 for n in nums[-1:])
        info.update(truth=truth, reward=round(reward, 2), correct=correct, right_number=correct or mentioned)
    yield info


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.path = self.path.split("?")[0]
        if self.path in ("/", "/index.html"):
            with open(os.path.join(STATIC, "index.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if self.path == "/trajectories":
            p = os.path.join(HERE, "trajectories.html")
            if os.path.exists(p):
                with open(p, "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
        if self.path == "/api/info":
            info = {"model": "Qwen2.5-0.5B-Instruct", "has_adapter": HAS_ADAPTER, "device": str(MODEL.device),
                    "training_log": read_json(os.path.join(HERE, ADAPTER_DIR, "training_log.json")),
                    "eval": read_json(os.path.join(HERE, "eval_results.json"))}
            return self._send(200, json.dumps(info).encode(), "application/json")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/chat":
            return self._send(404, b"not found", "text/plain")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            which = body.get("model")
            history = [{"role": m["role"], "content": str(m["content"])[:4000]}
                       for m in body.get("messages", [])[-12:] if m.get("role") in ("user", "assistant")]
            temperature = max(0.0, min(1.5, float(body.get("temperature", 0))))
            assert which in ("trained", "untrained") and history and history[-1]["role"] == "user"
        except Exception:
            return self._send(400, b"bad request", "text/plain")
        if which == "trained" and not HAS_ADAPTER:
            return self._send(409, b"no trained adapter yet", "text/plain")
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write((json.dumps({"type": "queued"}) + "\n").encode())
        self.wfile.flush()
        with GPU:  # one answer at a time on the laptop GPU
            try:
                for ev in chat_events(history, which, temperature):
                    self.wfile.write((json.dumps(ev) + "\n").encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass


if __name__ == "__main__":
    print(f"open http://{HOST}:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
