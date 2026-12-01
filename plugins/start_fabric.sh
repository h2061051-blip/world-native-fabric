#!/usr/bin/env bash
# Start the world-native fabric in the foreground (CTRL-C to stop).
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${DIR}:${PYTHONPATH:-}"
MODEL="${1:-claude-sonnet-5-5}"
PORT="${PORT:-8899}"
exec python3 -m fabric_pkg.fabric --port "${PORT}" --model "${MODEL}"