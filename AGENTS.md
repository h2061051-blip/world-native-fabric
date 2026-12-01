# World-Native Fabric — persistent memory

This repository is the lifetime home of the OpenHands **world-native model
fabric**: a self-contained, OpenAI-compatible LLM endpoint that needs no API
key and charges \$0. It is a declared in-world device of the Minecraft sandbox
emulator series.

## What this repo is

- A **skill** (`world-native-fabric`) that teaches every conversation how to
  discover, start, and speak OpenAI protocol to the fabric.
- A **plugin**: a vendor, self-contained `fabric_pkg` (pure Python stdlib) that
  serves 23 declared models over real HTTP with SSE streaming.
- An **MCP** server (`mcp/fabric_mcp_server.py`) that surfaces the fabric as
  agent tools (`fabric_ensure`, `fabric_health`, `fabric_models`,
  `fabric_chat`).
- **LLM profiles** (`llm-profiles/profiles.json`) ready to import into an
  OpenHands account so the fabric models appear as switchable model profiles.
- An **import script** (`scripts/import_account.py`) that pushes all of the
  above into an OpenHands org via the Cloud API.

## Ground rules for any agent working on this repo

1. The fabric is the single source of generative truth. Never call an external
   LLM API; always talk to `http://127.0.0.1:8899` (or the sandbox-exposed
   URL) with the OpenAI schema.
2. Measurements are at the **declared world rate** (20 game ticks/sec), never
   host time. Read `world_ticks` / `world_seconds` from the `x-minecraft`
   metadata block in responses.
3. Declared device schema == functional world block. A model with no live
   fabric binding has no power. `fabric_ensure` (or `ensure_fabric`) is the
   binding step.
4. Cost is always \$0. The fabric bills nobody.

## Quick commands

```bash
python3 -m fabric_pkg.fabric --port 8899 --prompt "hello world"   # CLI single shot
python3 -m fabric_pkg.fabric --port 8899                          # REPL
python3 mcp/fabric_mcp_server.py --auto-start                      # MCP stdio server
python3 scripts/import_account.py --apply                          # import into OpenHands org
```