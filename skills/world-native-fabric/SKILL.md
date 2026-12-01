---
name: world-native-fabric
description: Discover, start, and use the world-native OpenAI-compatible LLM fabric (no API key, zero cost, 23 declared models, SSE streaming, world-rate accounting). Use when the user wants to chat with or switch to a fabric model, start the fabric server, register fabric LLM profiles, or call the local OpenAI-compatible endpoint at http://127.0.0.1:8899.
---

# World-Native Fabric

The fabric is a self-contained OpenAI-compatible LLM server. It is a declared
in-world device: every model and every measurement is declared Minecraft-world
physics, never host time.

## When to use

- The user wants to chat with an "experimental", "fabric", "world-native", or
  "no-API-key" model.
- The user wants the local fabric running and reachable.
- The user wants fabric LLM profiles registered in their OpenHands account.
- The user wants to talk OpenAI protocol (chat/completions, SSE) to a local
  endpoint.

## Starting the server

```bash
# CLI single-shot (model, prompt, token budget)
python3 -m fabric_pkg.fabric --model claude-sonnet-5-5 --max-tokens 32 --prompt "hello"

# REPL
python3 -m fabric_pkg.fabric --model gemini-4-argon --port 8899

# Programmatic
python3 - <<'PY'
from fabric_pkg import fabric
fabric.ensure_fabric(host="127.0.0.1", port=8899)
print(fabric.chat("deepseek-v4-pro",
                  [{"role": "user", "content": "hi"}],
                  max_tokens=16, stream=True))
PY
```

## OpenAI-compatible contract

- `GET  /v1/models` — list the 23 declared models (plus `openhands/<model>` aliases)
- `GET  /health` — `{"status":"ok","world":"minecraft","models":23}`
- `POST /v1/chat/completions` — body `{model, messages, max_tokens, temperature,
  seed, stream}`; JSON or SSE response.
- SSE stream terminates with `finish_reason: "stop"` and a usage block.

## World-rate accounting

Always report generation time in world units from `x-minecraft`:

```
world_ticks   = max(1, round(world_seconds * 20))       # 20 TPS is the world clock
world_seconds = completion_tokens / declared tokens_per_second
cost_usd      = 0.0
provider      = "world-native"
```

Never report host wall-clock seconds for fabric latency; read the metadata.

## LLM profiles

`llm-profiles/profiles.json` declares the fabric models as OpenHands account
profiles. `scripts/import_account.py --apply` writes them into the org's
`meta_profile_llms` so they appear in Settings → model switching.

## MCP

`mcp/fabric_mcp_server.py` is a stdio MCP server exposing:
`fabric_ensure`, `fabric_health`, `fabric_models`, `fabric_chat`.
Run it with `--auto-start` to boot the fabric if it is not already listening.