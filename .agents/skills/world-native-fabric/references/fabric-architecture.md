# Fabric architecture

## Endpoint

`WorldFabric` is a `http.server.ThreadingHTTPServer` backed by
`_FabricHandler` (OpenAI-compatible REST + SSE). Thread-per-request; the
server runs on a daemon thread so it never blocks an agent process.

## Model engine

`WorldModelEngine` is a deterministic, per-model generative engine. A single
`random.Random` is seeded from `(model, messages, seed)`, and a
`FamilyProfile` vocabulary (openers / mid / closers) produces token streams at
each model's declared `world_tokens_per_second`. Determinism means the same
request always yields the same completion world.

## Declared model set

`openhands_models.py` declares 23 real reference models (Anthropic, OpenAI,
Google, DeepSeek, Kimi, MiniMax, GLM, Qwen, Mistral/Devstral, NVIDIA Nemotron)
as `DeviceArchitecture` records (`kind="llm"`, `provider="world-native"`,
`world_tokens_per_second`, `context_tokens`, and list pricing). Each model is
served by the fabric without any external key.

## World-rate accounting

Every completion response embeds `x-minecraft`:

```
world_seconds = completion_tokens / declared_tokens_per_second
world_ticks   = max(1, round(world_seconds * 20))   # world clock = 20 TPS
cost_usd      = 0.0
provider      = "world-native"
```

## Binding ("no power without a block")

The Episode-3 law holds here too: a model declaration is only *powered* once
the fabric server is actually listening. `ensure_fabric()` (launcher) or the
MCP tool `fabric_ensure` performs that binding step. Profile base URLs point
at the bound endpoint.

## Files

- `plugins/fabric_pkg/fabric.py` — server + engine + client + CLI
- `plugins/fabric_pkg/openhands_models.py` — declared model set
- `plugins/fabric_pkg/devices.py` — device catalogue + fabric merge
- `plugins/fabric_pkg/providers.py` — token estimator (`estimate_words`)
- `mcp/fabric_mcp_server.py` — MCP tools over stdio
- `llm-profiles/profiles.json` — account LLM profiles
- `scripts/import_account.py` — org import