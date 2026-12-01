#!/usr/bin/env python3
"""MCP stdio server exposing the world-native fabric as agent tools.

Speaks the MCP stdio transport (newline-delimited JSON-RPC 2.0). Tools:

  fabric_ensure  -> start the fabric on localhost:PORT if it is not up
  fabric_health  -> GET /health
  fabric_models  -> GET /v1/models (23 declared models)
  fabric_chat    -> POST /v1/chat/completions (params: model, message,
                    max_tokens, system)

Run inside the repo:  python3 mcp/fabric_mcp_server.py --auto-start
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (REPO, os.path.join(REPO, "plugins")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from minecraft_sandbox.archlab import fabric as _fabric
    FABRIC = _fabric
except Exception:
    from fabric_pkg import fabric as _fabric
    FABRIC = _fabric

PROTOCOL_VERSION = "2025-03-26"

_server = None
_port = 8899


class FabricServerBundle:
    def __init__(self):
        self.server = None

    def ensure(self, port):
        global _port
        _port = port
        if self.server is None:
            try:
                self.server = FABRIC.WorldFabric(host="127.0.0.1", port=port)
                self.server.start()
            except OSError:
                # already listening elsewhere; probe-only mode
                self.server = None

    def health(self):
        return _get("/health")

    def models(self):
        return _get("/v1/models")

    def chat(self, model, message, max_tokens=32, system=None):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": message})
        body = json.dumps({
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": False,
        }).encode()
        with urllib.request.urlopen(
            urllib.request.Request(
                f"http://127.0.0.1:{_port}/v1/chat/completions",
                data=body, headers={"Content-Type": "application/json"},
                method="POST"), timeout=30) as r:
            return json.load(r)


_bundle = FabricServerBundle()


def _base():
    return f"http://127.0.0.1:{_port}"


def _get(path):
    with urllib.request.urlopen(_base() + path, timeout=10) as r:
        return json.load(r)


TOOLS = [
    {
        "name": "fabric_ensure",
        "description": "Start the world-native fabric on localhost if it is not already listening. Returns the base URL and model count.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "port": {"type": "integer", "default": 8899}
            },
        },
    },
    {
        "name": "fabric_health",
        "description": "Return the fabric health payload (status, world, model count).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "fabric_models",
        "description": "List the declared fabric models served at /v1/models.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "fabric_chat",
        "description": "Chat with a fabric model via POST /v1/chat/completions. Returns the OpenAI schema payload with x-minecraft world-rate metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string"},
                "message": {"type": "string"},
                "max_tokens": {"type": "integer", "default": 32},
                "system": {"type": "string"},
            },
            "required": ["model", "message"],
        },
    },
]


def _tools_result():
    return {"tools": TOOLS}


def _call_tool(name, args):
    try:
        if name == "fabric_ensure":
            port = int((args or {}).get("port", 8899))
            _bundle.ensure(port)
            return {"content": [{
                "type": "text",
                "text": json.dumps({"status": "running",
                                    "base_url": _base(),
                                    "models": len(FABRIC.all_fabric_models())}),
            }], "isError": False}
        if name == "fabric_health":
            return {"content": [{"type": "text",
                                 "text": json.dumps(_bundle.health())}],
                    "isError": False}
        if name == "fabric_models":
            return {"content": [{"type": "text",
                                 "text": json.dumps(_bundle.models())}],
                    "isError": False}
        if name == "fabric_chat":
            data = _bundle.chat(args.get("model"), args.get("message"),
                                int(args.get("max_tokens", 32)),
                                args.get("system"))
            return {"content": [{"type": "text", "text": json.dumps(data)}],
                    "isError": False}
        return {"content": [{"type": "text",
                             "text": "unknown tool: " + name}],
                "isError": True}
    except Exception as e:  # noqa: BLE001
        return {"content": [{"type": "text", "text": str(e)}],
                "isError": True}


def _handle(msg):
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": mid,
                "result": {"protocolVersion": PROTOCOL_VERSION,
                           "capabilities": {"tools": {}},
                           "serverInfo": {"name": "world-native-fabric",
                                          "version": "1.0.0"}}}
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": _tools_result()}
    if method == "tools/call":
        result = _call_tool(msg.get("params", {}).get("name"),
                            msg.get("params", {}).get("arguments"))
        return {"jsonrpc": "2.0", "id": mid, "result": result}
    return {"jsonrpc": "2.0", "id": mid,
            "error": {"code": -32601, "message": "method not found: " + str(method)}}


def main():
    global _port
    p = argparse.ArgumentParser(description="world-native fabric MCP server")
    p.add_argument("--auto-start", action="store_true",
                   help="start the fabric on this port if not already up")
    p.add_argument("--port", type=int, default=8899)
    args = p.parse_args()
    _port = args.port
    if args.auto_start:
        _bundle.ensure(args.port)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        out = _handle(msg)
        if out is not None:
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()