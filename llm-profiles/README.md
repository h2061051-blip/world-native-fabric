# LLM profiles (world-native fabric)

`profiles.json` declares the fabric models as OpenHands account-level LLM
profiles. They are imported into `meta_profile_llms` so they appear in
Settings → LLM model switching, alongside the current default provider.

Each profile points `base_url` at the world-native fabric
(`http://127.0.0.1:8899/v1`), uses a dummy key, charges `$0`, and resolves
through the fabric's OpenAI-compatible endpoint either in-sandbox or on localhost.

Import with:

```bash
export OPENHANDS_API_KEY=...
python3 scripts/import_account.py --apply
```

The importer writes each profile through the account API
(`POST /api/organizations/{org}/profiles/{name}`), installs the skill via
`POST /api/v1/skills/marketplace-skills`, and registers the org MCP server
`world-fabric` (`POST /api/organizations/{org}/mcp-servers`). Profiles are
then listed by `GET /api/organizations/{org}/profiles` and are selectable in
Settings → model switching. Base URL is the in-sandbox fabric
(`http://127.0.0.1:8899/v1`); the MCP server auto-starts the fabric in every
conversation so the profiles are immediately usable.

## Profile list

- claude-opus-5-5, claude-sonnet-5-5, claude-haiku-5-5
- gpt-6.2-sol, gpt-5.6, gpt-5.3-codex
- gemini-4-argon, gemini-3.1-pro
- deepseek-v4-pro, deepseek-v4-flash, deepseek-chat
- kimi-k3.1-pro, glm-5.3, qwen3-coder-480b, devstral-2512, nemotron-3.5-lightning-30b-a3b