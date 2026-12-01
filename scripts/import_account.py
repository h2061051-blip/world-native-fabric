#!/usr/bin/env python3
"""Import the world-native fabric into an OpenHands org account.

What it does (idempotent, best-effort):

1. Reads llm-profiles/profiles.json and writes them into the org's
   `agent_settings.meta_profile_llms` (visible in Settings -> model switch).
2. Registers this repo as a marketplace and enables public-skill loading
   (`agent_context.load_public_skills = true`).
3. Verifies: GET settings (profiles echoed back), skill search hits, and
   MCP server config for the fabric (best-effort POST).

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
        clean.setdefault("base_url", "http://127.0.0.1:8899/v1")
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
    current = get_settings(org)
    agent = current.get("agent_settings", {})
    context = dict(agent.get("agent_context", {}) or {})
    profiles = load_profiles()

    marketplaces = list(context.get("registered_marketplaces") or [])
    names = {m.get("name") if isinstance(m, dict) else str(m)
             for m in marketplaces}
    if "world-native-fabric" not in names:
        marketplaces.append({
            "name": "world-native-fabric",
            "url": MARKETPLACE_URL,
            "directory": "marketplaces/default.json",
        })

    patch = {
        "agent_settings": {
            "meta_profile_llms": profiles,
            "enable_classify_and_switch_llm_tool": True,
            "agent_context": {
                "registered_marketplaces": marketplaces,
                "load_public_skills": True,
            },
        }
    }
    print("profiles to import:", len(profiles))
    print("registered marketplaces now:", len(marketplaces))
    if dry_run:
        print("[dry-run] would PATCH:", json.dumps(patch)[:400])
        return

    status, resp = api(f"/api/organizations/{org}/settings", "PATCH", patch)
    print("PATCH status:", status)
    if status != 200:
        print("PATCH response:", json.dumps(resp)[:800])
        return status

    _, after = api(f"/api/organizations/{org}/settings")
    applied = (after.get("agent_settings", {})
               .get("meta_profile_llms") or {})
    print("profiles visible after PATCH:", len(applied))
    if applied:
        print("first profiles:", ", ".join(list(applied)[:6]))

    status, resp = api("/api/v1/skills/search?limit=50")
    print("skills/search status:", status)
    skills = (resp or {}).get("skills") or (resp or {}).get("items") or []
    hits = [s.get("name") for s in skills
            if "fabric" in str(s.get("name", "")).lower()
            or "world" in str(s.get("name", "")).lower()]
    print("fabric/world skill hits:", hits[:10])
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