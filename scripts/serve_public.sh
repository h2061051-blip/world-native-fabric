#!/usr/bin/env bash
# Ensure the fabric is served on the public gateway port; restart if it drops.
# Idempotent: safe to run from cron / conversation start.
# Set FABRIC_PORT (default 12000 = WORKER_1 on the platform gateway).
set -uo pipefail
PORT="${FABRIC_PORT:-12000}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if curl -sf -m 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "fabric already up on :${PORT}"
  exit 0
fi
nohup python3 "${DIR}/scripts/serve_public.py" --port "${PORT}" \
  >> "/tmp/fabric_public_${PORT}.log" 2>&1 &
echo "fabric ha start on :${PORT} pid $!"
sleep 2
curl -sf -m 3 "http://127.0.0.1:${PORT}/health" && echo " -> ok" || echo " -> still starting"