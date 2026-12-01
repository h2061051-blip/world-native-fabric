#!/usr/bin/env python3
"""Launcher for the world-native fabric.

Handles both live in this repo (plugins/fabric_pkg) and the installed
minecraft_sandbox archlab package. `ensure_fabric` is a no-op (returns the
running server) if the fabric is already listening on the port.

Usage:
    python3 fabric_launcher.py start [--port 8899] [--model claude-sonnet-5-5]
    python3 fabric_launcher.py shell [--port 8899] [--model claude-sonnet-5-5]
    python3 fabric_launcher.py chat --prompt "hello" [--model claude-sonnet-5-5]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def load_fabric():
    """Prefer the installed sandbox package, else the vendored copy."""
    try:
        from minecraft_sandbox.archlab import fabric
        return fabric
    except Exception:
        from fabric_pkg import fabric
        return fabric


def ensure_fabric(port=8899, host="127.0.0.1"):
    fabric = load_fabric()
    fabric.ensure_fabric(host=host, port=port)
    return fabric


def main(argv=None):
    p = argparse.ArgumentParser(description="world-native fabric launcher")
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("start")
    s.add_argument("--port", type=int, default=8899)
    s.add_argument("--model", default="claude-sonnet-5-5")
    c = sub.add_parser("chat")
    c.add_argument("--port", type=int, default=8899)
    c.add_argument("--model", default="claude-sonnet-5-5")
    c.add_argument("--prompt", required=True)
    c.add_argument("--max-tokens", type=int, default=32)
    sh = sub.add_parser("shell")
    sh.add_argument("--port", type=int, default=8899)
    sh.add_argument("--model", default="claude-sonnet-5-5")
    args = p.parse_args(argv)
    if not args.cmd:
        p.print_help()
        return 1
    fabric = load_fabric()
    srv = fabric.WorldFabric(host="127.0.0.1", port=args.port)
    srv.start()
    base = srv.base_url
    if args.cmd == "start":
        print(json.dumps({"status": "running", "base_url": base,
                          "models": len(fabric.all_fabric_models())}))
        try:
            import time
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
        finally:
            srv.stop()
        return 0
    if args.cmd == "chat":
        out = fabric.chat(args.model,
                          [{"role": "user", "content": args.prompt}],
                          max_tokens=args.max_tokens, stream=True,
                          base_url=base)
        print(out["text"])
        if out["meta"]:
            print("meta:", json.dumps(out["meta"]))
        srv.stop()
        return 0
    if args.cmd == "shell":
        try:
            fabric.repl_chat(args.model, max_tokens=128)
        finally:
            srv.stop()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())