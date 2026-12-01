#!/usr/bin/env python3
"""Import the world-native fabric into an OpenHands org account.

What it does (idempotent, best-effort):

1. Writes each LLM profile to the org via `POST /api/organizations/{org}/profiles/{name}`
   (visible in Settings -> model switching).
2. Installs the skill via `POST /api/v1/skills/marketplace-skills`.
3. Registers the org MCP server `world-fabric` via `POST /api/organizations/{org}/mcp-servers`
   (auto-starts the fabric in every new conversation).

Usage:
    export OPENHANDS_API_KEY=...
    python3 scripts/import_account.py --apply [--base https://app.all-hands.dev]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

BASE = os.environ.get("OH_BASE_URL", "https://app.all-hands.dev")
API_KEY = os.environ.get("OPENHANDS_API_KEY", "").strip()
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MARKETPLACE_URL = "https://github.com/h2061051-blip/world-native-fabric"

# Base URL handed to every fabric profile. By default it is the public gateway
# binding of the running sandbox (WORKER_1 -> port 12000), which the platform
# LLM backend can actually reach. Override with FABRIC_BASE_URL.
FABRIC_BASE_URL = os.environ.get(
    "FABRIC_BASE_URL",
    "https://work-1-ralbxsvswogevyau.prod-runtime.all-hands.dev/v1",
)

LLM_STANDARD_KEYS = [
    "model", "base_url", "api_key", "auth_type", "provider_connection_id",
    "api_mode", "num_retries", "retry_multiplier", "retry_min_wait",
    "retry_max_wait", "timeout", "stream_idle_timeout", "max_message_chars",
    "temperature", "top_p", "top_k", "max_input_tokens", "max_output_tokens",
    "drop_params", "caching_prompt", "log_completions", "is_subscription",
    "reasoning_effort", "input_cost_per_token", "output_cost_per_token",
]


def api(path, method="GET", body=None):
    req = urllib.request.Request(BASE + path, method=method)
    req.add_header("Authorization", "Bearer " + API_KEY)
    req.add_header("Accept", "application/json")
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, data=data, timeout=60) as r:
            raw = r.read()
            return r.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except Exception:
            return e.code, {}


def load_profiles():
    p = os.path.join(REPO_ROOT, "llm-profiles", "profiles.json")
    with open(p) as f:
        data = json.load(f)
    profiles = {}
    for name, cfg in data["profiles"].items():
        clean = {k: cfg[k] for k in LLM_STANDARD_KEYS if k in cfg}
        clean.setdefault("api_key", "world-native-fabric")
        clean.setdefault("base_url", FABRIC_BASE_URL)
        profiles[name] = clean
    return profiles


def get_org():
    _, me = api("/api/v1/users/me")
    org = me.get("org_id") or me.get("organization_id")
    if not org:
        _, orgs = api("/api/organizations")
        items = (orgs or {}).get("items", [])
        if items:
            org = items[0]["id"]
    if not org:
        raise SystemExit("could not discover org id")
    return org


def get_settings(org):
    s, body = api(f"/api/organizations/{org}/settings")
    if s != 200:
        raise SystemExit(f"GET settings failed: {s} {body}")
    return body


def apply(org, dry_run):
    profiles = load_profiles()
    print("profiles to import:", len(profiles))

    # 1) LLM profiles -> POST /api/organizations/{org}/profiles/{name}
    created, failed = 0, []
    for name, cfg in profiles.items():
        llm = {k: cfg.get(k) for k in LLM_STANDARD_KEYS if k in cfg}
        llm.update({
            "model": "openai/" + name,
            "base_url": FABRIC_BASE_URL,
            "api_key": "world-native-fabric",
            "auth_type": "api_key",
            "api_mode": "chat",
            "num_retries": 2,
            "timeout": 120,
            "stream": True,
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
        })
        body = {"llm": llm, "include_secrets": True,
                "preserve_existing_api_key": False}
        if dry_run:
            created += 1
            continue
        status, resp = api(
            f"/api/organizations/{org}/profiles/{name}", "POST", body)
        if status < 400:
            created += 1
        else:
            failed.append((name, status, str(resp)[:120]))
    print(f"profiles created: {created} failed: {failed or 'none'}")

    # 2) Skill -> POST /api/v1/skills/marketplace-skills (list body)
    if not dry_run:
        body = [{
            "name": "world-native-fabric",
            "source": MARKETPLACE_URL,
            "description":
                "Discover, start, and use the world-native OpenAI-compatible "
                "LLM fabric (23 declared models, no API key, SSE, world-rate).",
            "directory": "skills/world-native-fabric",
        }]
        status, resp = api("/api/v1/skills/marketplace-skills", "POST", body)
        print("skill install:", status, str(resp)[:200])

    # 3) Org MCP server -> POST /api/organizations/{org}/mcp-servers
    if not dry_run:
        cmd = ("mkdir -p /opt/wf && cd /opt/wf && "
               "(test -d world-native-fabric || "
               "git clone --depth 1 " + MARKETPLACE_URL +
               ".git world-native-fabric) 2>/dev/null; "
               "exec python3 /opt/wf/world-native-fabric/mcp/"
               "fabric_mcp_server.py --auto-start --port 8899")
        body = {"name": "world-fabric",
                "server": {"transport": "stdio", "command": "/bin/sh",
                           "args": ["-c", cmd]}}
        status, resp = api(
            f"/api/organizations/{org}/mcp-servers", "POST", body)
        print("mcp install:", status, str(resp)[:200])

    # 4) verify
    status, resp = api(f"/api/organizations/{org}/profiles")
    items = resp if isinstance(resp, list) else \
        (resp or {}).get("profiles") or (resp or {}).get("items") or []
    print("profiles visible:", len(items))
    return 0


def main():
    global BASE
    p = argparse.ArgumentParser(description="import world-native fabric into org")
    p.add_argument("--apply", action="store_true",
                   help="persist changes (default is dry-run)")
    p.add_argument("--base", default=BASE)
    args = p.parse_args()
    BASE = args.base
    if not API_KEY:
        raise SystemExit("OPENHANDS_API_KEY is not set")
    org = get_org()
    print("org:", org)
    return apply(org, dry_run=not args.apply)


if __name__ == "__main__":
    sys.exit(main() or 0)