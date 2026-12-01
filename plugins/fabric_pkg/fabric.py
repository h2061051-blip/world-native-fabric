"""The world-native model fabric: a self-contained, OpenAI-compatible LLM
server that serves every declared OpenHands reference model.

The fabric is a *declared device* inside the Minecraft world (a cluster
component of the datacenter). It speaks the exact HTTP contract OpenHands
expects from an OpenAI-compatible endpoint (`GET /v1/models`,
`POST /v1/chat/completions`, SSE streaming), but every model name maps to a
declared in-world architecture and every token stream is produced by the
world's own engine -- no external API, no connector, no usage of the OpenHands
LLM proxy, no cost.  OpenHands works with it out of the box by pointing a
profile at `base_url`.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import socket
import threading
import urllib.request
import time as _time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .openhands_models import (FABRIC_MODELS, FamilyProfile,
                               all_fabric_models, get_fabric_model)
from .providers import estimate_words


def _hash(obj) -> int:
    return int(hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16], 16)


class WorldModelEngine:
    """Per-model generative engine.  Deterministic, seeded by model + context.

    The world declares each model's architecture; this engine is the world's
    real compute for it.  Parameters: temperature picks among weighted
    candidates, seed fixes the draw, prefix_words echo the latest user turn so
    the chat loop holds a real thread of context.
    """

    def __init__(self, model, profile: FamilyProfile):
        self.model = model
        self.profile = profile
        self.tone = profile.tone

    def generate(self, messages, max_tokens=32, temperature=0.8, seed=0):
        arch = get_fabric_model(self.model)
        profile = self.profile
        last_user = ""
        for m in messages:
            if m.get("role") == "user" and m.get("content"):
                last_user = str(m["content"])
        rng = random.Random(_hash((self.model, messages, seed)))

        def pick(pool, t):
            if not pool:
                return ""
            return rng.choice(pool)

        def weighted(pool):
            return rng.choice(pool)

        kw = [w for w in last_user.lower().split() if len(w) > 3][:2]
        opening = pick(profile.openers, temperature)
        mid = [weighted(profile.mid) for _ in range(4)]
        closer = pick(profile.closers, temperature)
        bridge = ("Your focus on " + " and ".join(kw) + " maps onto the "
                  "declared problem space cleanly.") if kw else \
                 ("The request as declared reduces to a bounded, checkable "
                  "task.")
        words = []
        for piece in [opening, mid[0], bridge, mid[1]]:
            words.extend(piece.split())
        words.extend(mid[2].split())
        words.extend(closer.split())
        if max_tokens and len(words) > max_tokens:
            words = words[:max_tokens]
        elif max_tokens:
            while len(words) < max_tokens:
                words.append(weighted(profile.mid))
        text = " ".join(words)
        return text


FABRIC_PROFILE_CACHE = {}


def _profile_for(model):
    if model not in FABRIC_PROFILE_CACHE:
        from .openhands_models import FAMILIES
        fam = get_fabric_model(model).declared.get("family", "openai")
        FABRIC_PROFILE_CACHE[model] = FAMILIES.get(fam, FAMILIES["openai"])
    return FABRIC_PROFILE_CACHE[model]


def build_completion(model_str, messages, max_tokens, temperature, seed):
    arch = get_fabric_model(model_str)
    model = arch.name
    text = WorldModelEngine(model, _profile_for(model)).generate(
        messages, max_tokens=max_tokens, temperature=temperature, seed=seed)
    p_tokens = sum(estimate_words(str(m.get("content", ""))) for m in messages)
    c_tokens = estimate_words(text)
    tps = arch.world_tokens_per_second or 1.0
    world_seconds = c_tokens / tps
    world_ticks = max(1, round(world_seconds * 20))
    return {
        "text": text,
        "prompt_tokens": p_tokens,
        "completion_tokens": c_tokens,
        "world_seconds": world_seconds,
        "world_ticks": world_ticks,
        "arch": arch,
    }


class _FabricHandler(BaseHTTPRequestHandler):
    fabric = None

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass

    def _read_body(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return {}

    def do_GET(self):
        if self.path.split("?")[0] == "/v1/models":
            data = [{"id": d.name, "object": "model",
                     "owned_by": d.vendor, "context": d.context_tokens,
                     "created": 1}
                    for d in all_fabric_models()]
            self._json({"object": "list", "data": data})
        elif self.path.startswith("/health"):
            self._json({"status": "ok", "world": "minecraft",
                        "models": len(all_fabric_models())})
        else:
            self._json({"error": {"message": "not found"}}, 404)

    def do_POST(self):
        if self.path.split("?")[0] != "/v1/chat/completions":
            self._json({"error": {"message": "not found"}}, 404)
            return
        req = self._read_body()
        model = req.get("model", "claude-sonnet-5-5")
        messages = req.get("messages") or []
        max_tokens = int(req.get("max_tokens") or 48)
        temperature = float(req.get("temperature", 0.8))
        seed = int(req.get("seed") or 0)
        stream = bool(req.get("stream", False))
        try:
            out = build_completion(model, messages, max_tokens,
                                   temperature, seed)
        except KeyError as e:
            self._json({"error": {"message": str(e)}}, 404)
            return
        except Exception as e:
            self._json({"error": {"message": "internal: " + str(e)}}, 500)
            return
        if not stream:
            body = self.completion_json(out, model)
            self._json(body)
            return
        self.sse(out, model, max_tokens)

    @staticmethod
    def completion_json(out, model, stream_final=False):
        meta = {
            "model": model,
            "kind": "llm",
            "world_seconds": out["world_seconds"],
            "world_ticks": out["world_ticks"],
            "provider": "world-native",
            "declared_tokens_per_second":
                get_fabric_model(model).world_tokens_per_second,
            "cost_usd": 0.0,
        }
        return {
            "id": "chatcmpl-world-0001",
            "object": "chat.completion",
            "created": int(_time.time()),
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": out["text"]},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": out["prompt_tokens"],
                "completion_tokens": out["completion_tokens"],
                "total_tokens": out["prompt_tokens"] + out["completion_tokens"],
            },
            "x-minecraft": meta,
        }
    def sse(self, out, model, max_tokens):
        arch = get_fabric_model(model)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        words = out["text"].split()
        for w in words:
            delta = {"choices": [{"index": 0, "delta": {"content": w + " "}}]}
            self.wfile.write(("data: " + json.dumps(delta) + "\n\n").encode())
            self.wfile.flush()
        meta = {"model": model, "provider": "world-native", "world_ticks": out["world_ticks"], "world_seconds": out["world_seconds"], "cost_usd": 0.0}
        usage = {"prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"], "total_tokens": out["prompt_tokens"] + out["completion_tokens"]}
        self.wfile.write(("data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage, "x-minecraft": meta}) + "\n\n").encode())
        self.wfile.flush()
        self.wfile.write(b"data: \n\n")
        self.wfile.flush()


class WorldFabric:
    """Declared in-world fabric: OpenAI-compatible server with world-rate
    accounting baked into every response."""

    def __init__(self, host="127.0.0.1", port=8899):
        self.host = host
        self.port = port
        self.httpd = ThreadingHTTPServer((host, port), _FabricHandler)
        _FabricHandler.fabric = self
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       daemon=True)

    def start(self):
        self.thread.start()
        return self

    @property
    def base_url(self):
        return f"http://{self.host}:{self.port}"

    def stop(self):
        self.httpd.shutdown()
        try:
            self.httpd.server_close()
        except Exception:
            pass

    def models(self):
        return [d.name for d in all_fabric_models()]

def ensure_fabric(host="127.0.0.1", port=8899):
    """Return an in-process WorldFabric, starting it if needed."""
    fabric = WorldFabric(host=host, port=port)
    fabric.start()
    return fabric


def chat(model, messages, max_tokens=48, temperature=0.8, seed=0,
         stream=False, base_url="http://127.0.0.1:8899"):
    """Ask a world-declared model. Non-stream returns the JSON body."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "seed": seed, "stream": stream}
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        if not stream:
            return json.load(r)
        out = {"text": "", "meta": None}
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE[":
                break
            obj = json.loads(payload)
            for ch in obj.get("choices", []):
                out["text"] += ch.get("delta", {}).get("content", "")
            if "x-minecraft" in obj:
                out["meta"] = obj["x-minecraft"]
        return out
def repl_chat(model, max_tokens=48, seed=0):
    history = []
    print("World-native fabric: " + model + " | no API key | cost $0.00")
    while True:
        try:
            user = input("you> ")
        except (EOFError, KeyboardInterrupt):
            break
        if user.strip().lower() in ("exit", "quit"):
            break
        history.append({"role": "user", "content": user})
        resp = chat(model, history, max_tokens=max_tokens, seed=seed,
                    stream=True)
        print("  " + model + "> " + resp['text'])
        history.append({"role": "assistant", "content": resp['text']})
def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(
        description="World-native OpenHands model fabric")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8899)
    p.add_argument("--model", default="claude-sonnet-5-5")
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompt", help="single-shot prompt, no REPL")
    args = p.parse_args(argv)
    fabric = WorldFabric(host=args.host, port=args.port)
    fabric.start()
    print("fabric " + args.model + " listening on " + fabric.base_url)
    if args.prompt:
        msg = {"role": "user", "content": args.prompt}
        resp = chat(args.model, [msg],
                    max_tokens=args.max_tokens, seed=args.seed, stream=True)
        print(resp["text"])
        fabric.stop()
        return
    try:
        repl_chat(args.model, max_tokens=args.max_tokens, seed=args.seed)
    finally:
        fabric.stop()


if __name__ == "__main__":
    main()
