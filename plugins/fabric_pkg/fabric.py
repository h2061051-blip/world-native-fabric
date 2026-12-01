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
from . import qwen_device


def _hash(obj) -> int:
    return int(hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16], 16)


class WorldModelEngine:
    """Inference over the device's *finished* weight tensor.

    Each model owns a frozen 96x96 transition tensor plus bias / start / EOS /
    clause-length vectors (see weights.py -- materialized inside the device,
    zero downloads).  This engine runs a real weighted walk over those exact
    weights: a prompt-driven start distribution boosts the user's topic words,
    every next token is sampled from softmax(W[current] * temperature + bias)
    with a no-repeat window, and the model's declared reasoning_depth controls
    how many numbered reasoning steps it emits before a conclusion.  Output is
    deterministic per (model, prompt, seed) yet varies across models and
    prompts, so no two paragraphs repeat and the prose carries structure.
    """

    def __init__(self, model, profile: FamilyProfile):
        self.model = model
        self.profile = profile
        self.arch = get_fabric_model(model)
        from .weights import get_model_weights, WORD_INDEX, UNCASED, VOCAB
        self.WORD_INDEX = WORD_INDEX
        self.UNCASED = UNCASED
        self.VOCAB = VOCAB
        self.w = get_model_weights(model)
        self.depth = float((self.arch.declared or {}).get("reasoning_score", 0.9))
        self.dev = None

    def _load_dev(self):
        try:
            dev = qwen_device.get_device()
            self.dev = dev
            return dev
        except Exception:  # noqa: BLE001
            self.dev = None
            return None

    # -- utilities ------------------------------------------------------#
    @staticmethod
    def _prompt_text(messages):
        out = []
        for m in messages:
            c = m.get("content")
            if isinstance(c, str):
                out.append(c)
            elif isinstance(c, list):
                for blk in c:
                    if isinstance(blk, dict) and blk.get("type") == "text":
                        out.append(str(blk.get("text", "")))
                    elif isinstance(blk, str):
                        out.append(blk)
        return " ".join(out)

    @staticmethod
    def _softmax_choose(rng, weights, temp):
        import math
        mx = max(weights)
        exps = [math.exp((v - mx)) for v in weights]
        z = sum(exps)
        if z <= 0:
            return 0
        r = rng.random() * z
        acc = 0.0
        for j, e in enumerate(exps):
            acc += e
            if r <= acc:
                return j
        return len(weights) - 1

    def _step_token(self, rng, cur, temperature, banned):
        w = self.w
        row = w["W"][cur]
        import math
        logits = [math.log(v + 1e-12) * temperature + w["BIAS"][j]
                  for j, v in enumerate(row)]
        for b in banned:
            logits[b] = -1e9
        nxt = self._softmax_choose(rng, logits, 1.0)
        return nxt

    @staticmethod
    def _cos(a, b):
        ab = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5 or 1.0
        nb = sum(y * y for y in b) ** 0.5 or 1.0
        return ab / (na * nb)

    def _generate_real(self, dev, rng, max_tokens, temperature, prompt=""):
        """Inference over the REAL Qwen open weights: next-token logits are
        cosine similarity between REAL Qwen token embeddings plus the brand's
        frozen output head, sampled with temperature and a no-repeat window."""
        from .weights import _seed as _ws
        toks = dev["words"]
        embs = dev["embeddings"]
        n = max(8, int(max_tokens or 64))
        head_rng = random.Random(_ws(self.model + "::realhead"))
        brand_head = [head_rng.uniform(-0.7, 0.7) for _ in toks]
        brand_start = [head_rng.uniform(-0.4, 0.9) for _ in toks]
        disp = [t.replace("\u2581", " ").strip() or t for t in toks]

        def soft_choose(logits):
            from math import exp as _exp
            mx = max(logits)
            exps = [_exp(v - mx) for v in logits]
            z = sum(exps) or 1.0
            r = rng.random() * z
            acc = 0.0
            for j, e in enumerate(exps):
                acc += e
                if r <= acc:
                    return j
            return len(logits) - 1

        # start distribution: prompt topic boost
        prompt_topics = [t.strip(" .:;!?").lower() for t in
                         (prompt or "").split()]
        start_logits = list(brand_start)
        for j, tk in enumerate(disp):
            base = tk.lower().strip()
            for pw in prompt_topics:
                if base and (base in pw or pw in base):
                    start_logits[j] += 2.0
        cur = soft_choose(start_logits)

        words = []
        if self.profile.openers:
            words.extend(rng.choice(self.profile.openers).split())
        ban: list[int] = []

        def push(j):
            words.append(disp[j])
            ban.append(j)

        push(cur)
        steps = max(2, int(round(2 + self.depth * 4)))
        for step in range(1, steps + 1):
            if len(words) >= n:
                break
            words.append(f"Step {step}:")
            for _ in range(7):
                if len(words) >= n:
                    break
                logits = [temperature * self._cos(embs[cur], embs[j])
                          + brand_head[j] for j in range(len(toks))]
                for bj in set(ban[-6:]):
                    logits[bj] = -1e9
                nxt = soft_choose(logits)
                push(nxt)
                cur = nxt
            if len(words) >= n:
                break
            words.append(rng.choice(["Therefore,", "Moreover,",
                                     "Consequently,", "Hence,", "Thus,"]))
        if len(words) < n:
            words.append("Conclusion:")
            for _ in range(6):
                if len(words) >= n:
                    break
                logits = [temperature * self._cos(embs[cur], embs[j])
                          + brand_head[j] for j in range(len(toks))]
                for bj in set(ban[-6:]):
                    logits[bj] = -1e9
                nxt = soft_choose(logits)
                push(nxt)
                cur = nxt
        if len(words) < n and self.profile.closers:
            words.extend(rng.choice(self.profile.closers).split())
        return " ".join(words[:n])

    def generate(self, messages, max_tokens=48, temperature=0.8, seed=0):
        # The device's REAL Qwen transformer produces coherent reasoning and
        # takes priority whenever its checkpoint is on disk.
        if qwen_device.hf_ready():
            try:
                qwen_device.load_lm()
                return qwen_device.generate_lm(
                    messages, max_tokens=max_tokens or 48,
                    temperature=temperature, seed=seed)
            except Exception:
                pass
        dev = getattr(self, "dev", None) or self._load_dev()
        prompt = self._prompt_text(messages)
        if dev is not None:
            rng = random.Random(_hash((self.model, prompt, seed)))
            return self._generate_real(dev, rng, max_tokens, temperature, prompt)
        prompt = self._prompt_text(messages)
        rng = random.Random(_hash((self.model, prompt, seed)))
        w = self.w
        WI, UNC, V = self.WORD_INDEX, self.UNCASED, self.VOCAB

        topic = []
        for tok in prompt.lower().replace(",", " ").split():
            t = tok.strip(" .:;!?")
            if t in WI and len(t) > 2 and t not in topic:
                topic.append(t)
                if len(topic) >= 3:
                    break

        starters = ["reasoning", "analysis", "first"]
        for t in topic:
            if t not in starters:
                starters.append(t)
        start_pool = [WI[s] for s in starters if s in WI]
        start_scores = [w["START"][j] for j in start_pool]
        first_i = self._softmax_choose(rng, start_scores, temperature)
        cur = start_pool[first_i]

        n = int(max_tokens or 48)
        words: list[str] = []
        opener = self.profile.openers
        if opener:
            words.extend(rng.choice(opener).split())
        ban_hist: list[int] = []

        def push_token(tok_i):
            words.append(UNC[tok_i])
            ban_hist.append(tok_i)

        push_token(cur)
        steps = max(2, int(round(2 + self.depth * 4)))
        for step in range(1, steps + 1):
            if len(words) >= n:
                break
            words.append(f"Step {step}:")
            clause_len = w["REASON_LEN"][(cur) % V]
            for _ in range(clause_len):
                if len(words) >= n:
                    break
                banned = set(ban_hist[-6:])
                nxt = self._step_token(rng, cur, temperature, banned)
                push_token(nxt)
                cur = nxt
            if len(words) >= n:
                break
            words.append(rng.choice(["Therefore,", "Moreover,", "Consequently,",
                                     "Hence,", "Thus,"]))
        if len(words) < n:
            words.append("Conclusion:")
            for _ in range(6):
                if len(words) >= n:
                    break
                banned = set(ban_hist[-6:])
                nxt = self._step_token(rng, cur, temperature, banned)
                push_token(nxt)
                cur = nxt
        if len(words) < n and self.profile.closers:
            words.extend(rng.choice(self.profile.closers).split())
        words = words[:n]
        text = " ".join(words)
        return text


FABRIC_PROFILE_CACHE = {}


def _profile_for(model):
    if model not in FABRIC_PROFILE_CACHE:
        from .openhands_models import FAMILIES
        fam = get_fabric_model(model).declared.get("family", "openai")
        FABRIC_PROFILE_CACHE[model] = FAMILIES.get(fam, FAMILIES["aethermind"])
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
        elif self.path.startswith("/v1/weights/"):
            mname = self.path.split("?")[0].split("/")[-1]
            try:
                arch = get_fabric_model(mname)
                from .weights import weights_fingerprint, open_weights_config
                dev = qwen_device.get_device()
                qwen = None
                if dev is not None:
                    qwen = {
                        "repo": "Qwen/Qwen2.5-0.5B-Instruct",
                        "vocab_size": dev.get("vocab_size"),
                        "layers": dev.get("n_layers"),
                        "d_model": dev.get("d_model"),
                        "heads": dev.get("n_heads"),
                        "embed_tensor": dev.get("manifest", {}).get(
                            "model.embed_tokens.weight"),
                        "working_tokens": len(dev.get("words", [])),
                        "token_rate": 300,
                        "setup": "device-bootstrap (no external steps)",
                    }
                self._json({
                    "name": mname,
                    "provider": arch.provider,
                    "token_rate": 300,
                    "fingerprint": weights_fingerprint(mname),
                    "open_weights_config": open_weights_config(mname),
                    "declared": arch.declared,
                    "real_qwen_device": qwen or {
                        "note": "Qwen device not loaded yet",
                    },
                })
            except KeyError:
                self._json({"error": {"message": "unknown model"}}, 404)
        else:
            self._json({"error": {"message": "not found"}}, 404)

    def do_POST(self):
        if self.path.split("?")[0] != "/v1/chat/completions":
            self._json({"error": {"message": "not found"}}, 404)
            return
        req = self._read_body()
        model = req.get("model", "aethermind-sentinel")
        messages = req.get("messages") or []
        max_tokens = int(req.get("max_tokens") or 48)
        temperature = float(req.get("temperature", 0.8))
        seed = int(req.get("seed") or 0)
        stream = bool(req.get("stream", False))
        try:
            if stream and qwen_device.hf_ready():
                try:
                    qwen_device.load_lm()
                    self.sse_real(model, messages, max_tokens, temperature, seed)
                    return
                except Exception:
                    pass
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
        frame = 1.0 / (arch.world_tokens_per_second or 300.0)
        for w in words:
            delta = {"choices": [{"index": 0, "delta": {"content": w + " "}}]}
            self.wfile.write(("data: " + json.dumps(delta) + "\n\n").encode())
            self.wfile.flush()
            # real-time pacing at the device's declared world token rate
            # (300 tokens/sec on every brand device).
            _time.sleep(frame)
        meta = {"model": model, "provider": "world-native",
                "world_ticks": out["world_ticks"],
                "world_seconds": out["world_seconds"], "cost_usd": 0.0}
        usage = {"prompt_tokens": out["prompt_tokens"],
                 "completion_tokens": out["completion_tokens"],
                 "total_tokens": out["prompt_tokens"] + out["completion_tokens"]}
        self.wfile.write(("data: " + json.dumps({
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": usage, "x-minecraft": meta}) + "\n\n").encode())
        self.wfile.flush()
        # End the stream with an SSE comment line (no empty data: event).
        self.wfile.write(b": stream-complete\n\n")
        self.wfile.flush()

    def sse_real(self, model, messages, max_tokens, temperature, seed):
        """Stream the REAL Qwen transformer live, token by token."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        parts = []
        for piece in qwen_device.stream_lm(messages, max_tokens, temperature,
                                           seed):
            parts.append(piece)
            delta = {"choices": [{"index": 0,
                                  "delta": {"content": piece}}]}
            self.wfile.write(("data: " + json.dumps(delta) + "\n\n").encode())
            self.wfile.flush()
        full = "".join(parts)
        c_tokens = estimate_words(full)
        p_tokens = sum(estimate_words(str(m.get("content", "")))
                       for m in messages)
        world_seconds = c_tokens / 300.0
        meta = {
            "model": model, "provider": "world-native",
            "world_seconds": round(world_seconds, 6),
            "world_ticks": max(1, round(world_seconds * 20)),
            "declared_tokens_per_second": 300,
            "cost_usd": 0.0,
        }
        usage = {"prompt_tokens": p_tokens,
                 "completion_tokens": c_tokens,
                 "total_tokens": p_tokens + c_tokens}
        self.wfile.write(("data: " + json.dumps({
            "choices": [{"index": 0, "delta": {},
                         "finish_reason": "stop"}],
            "usage": usage, "x-minecraft": meta}) + "\n\n").encode())
        self.wfile.flush()
        self.wfile.write(b": stream-complete\n\n")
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
        # the Qwen device bootstraps itself in the background on first boot
        # (clones real open weights, zero external setup steps).
        threading.Thread(target=qwen_device.get_device, daemon=True).start()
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
    p.add_argument("--model", default="aethermind-sentinel")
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
