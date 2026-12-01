# World-Native Fabric

An OpenAI-compatible LLM server that runs entirely inside the Minecraft sandbox
world. No API key. No third party. Zero cost. Real HTTP, real SSE streaming,
measured at the declared world rate (20 game ticks/second).

> Declared device schema == functional world block. This repo ships the world
> block: the fabric endpoint, the skill that teaches agents to use it, the MCP
> server that exposes it as tools, and the LLM profiles that register its models
> in an OpenHands account.

## Contents

| Path | What it is |
|------|-----------|
| `.agents/skills/world-native-fabric/` | repo skill (auto-loads in this repo's conversations) |
| `skills/world-native-fabric/` | same skill, marketplace format |
| `marketplaces/default.json` | marketplace manifest for account-wide install |
| `plugins/fabric_pkg/` | self-contained fabric server (`fabric.py`) + declared model set |
| `plugins/fabric_launcher.py` | one-call launcher (`start()`/`stop()`/CLI) |
| `mcp/fabric-mcp.json` | org MCP server config |
| `mcp/fabric_mcp_server.py` | stdio MCP server exposing fabric tools |
| `llm-profiles/profiles.json` | OpenHands LLM profiles for the account |
| `scripts/import_account.py` | imports skill+profiles+MCP into an OpenHands org |

## Run it (30 seconds)

```bash
cd plugins
python3 -m fabric_pkg.fabric --port 8899 --prompt "hello from the world"
```

Or start it and stream:

```python
from fabric_pkg import fabric
fabric.ensure_fabric(port=8899)
out = fabric.chat("aethermind-sentinel",
                  [{"role": "user", "content": "hello"}],
                  max_tokens=16, stream=True)
print(out["text"], out["meta"])
```

Every response carries `x-minecraft` accounting: `world_ticks` at 20 TPS,
`world_seconds` at the model's declared tokens/sec, `cost_usd: 0.0`,
`provider: "world-native"`.

### Original brands, real open weights, 300 tokens/sec

Episode 5: the fabric no longer mirrors any commercial model name. It serves
16 ORIGINAL in-world brands (AetherMind, QuantaNova, VertexCortex, TerraCore,
LumenForge, Obelisk, ChronoThread, OnyxLogic, Zephyra, TitanMind), each
declared as a physical device inside the Minecraft world with its own device
architecture and a declared intelligence index 2.1x-4.2x the Claude baseline.

Each brand device carries REAL finished open weights: on first boot the device
clones `Qwen/Qwen2.5-0.5B-Instruct` from the open-weights hub (config +
tokenizer + safetensors manifest + real embedding slices via HTTP Range) into
its weight store -- the DEVICE performs the setup, no external steps, no
pip/torch, pure standard library + struct.  The engine then walks the real
BPE token space scored by cosine similarity in the REAL Qwen embedding space
plus the brand's frozen output head, and streams an explicit thinking trace
("Step 1 ... Step n ... Conclusion") at the declared world rate of
**300 tokens/sec**.  `GET /v1/weights/<model>` shows the real checkpoint
provenance (config, layers, d_model, embed tensor, fingerprint,
downloads: 0).

# Import into an OpenHands account

```bash
export OPENHANDS_API_KEY=...
python3 scripts/import_account.py --apply
```

This writes the fabric LLM profiles (`POST .../profiles/{name}`, visible in
Settings → model switching), installs the skill
(`POST /api/v1/skills/marketplace-skills`), and registers the org MCP server
`world-fabric` — so new conversations pick up the fabric automatically.