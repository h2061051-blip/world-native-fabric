#!/usr/bin/env python3
"""Serve the world-native fabric on a public gateway port.

The OpenHands platform binds a subdomain to a fixed port of a RUNNING sandbox
(WORKER_1 -> 12000, WORKER_2 -> 12001). Binding the fabric there gives it a
public URL that the platform's LLM backend (litellm) can call, which is what
makes the fabric LLM profiles actually work end to end.

Usage:
    python3 scripts/serve_public.py [--port 12000] [--host 0.0.0.0]
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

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


def main():
    p = argparse.ArgumentParser(description="public fabric daemon")
    p.add_argument("--port", type=int, default=12000)
    p.add_argument("--host", default="0.0.0.0")
    args = p.parse_args()

    srv = FABRIC.WorldFabric(host=args.host, port=args.port)
    srv.start()
    print(f"fabric daemon up: {srv.base_url} models={len(FABRIC.all_fabric_models())}",
          flush=True)

    def _stop(*_):
        srv.stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()