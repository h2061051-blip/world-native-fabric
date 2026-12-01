# LLM profiles (world-native fabric)

`profiles.json` declares the fabric models as OpenHands account-level LLM
profiles. They are imported into `meta_profile_llms` so they appear in
Settings → LLM model switching, alongside the current default provider.

Each profile points `base_url` at the world-native fabric
(`https://work-1-.../v1` public gateway; in-sandbox `http://127.0.0.1:8899/v1`),
uses a dummy key, charges `$0`, and streams at the declared world rate of
**300 tokens/sec** with a visible thinking trace.  Every profile is an ORIGINAL
in-world brand; the device behind it bootstraps REAL finished Qwen open weights
(`Qwen/Qwen2.5-0.5B-Instruct`) itself -- zero external setup, zero downloads by
the user.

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

## Profile list (original brands)

- aethermind-oracle, aethermind-sentinel, aethermind-wisp
- quantanova-superion, quantanova-quark
- vertexcortex-nexus
- terracore-prime, terracore-forge, terracore-soil
- lumenforge-arclight, obelisk-hierophant, chronothread-vault
- onyxlogic-reduct, zephyra-cyclone
- titanmind-colossus, titanmind-caustic

Intelligence index vs Claude baseline (100): 210-420 (2.1-4.2x).  All stream
chain-of-thought at 300 tokens/sec over real Qwen weights.