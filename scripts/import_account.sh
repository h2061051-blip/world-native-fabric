#!/usr/bin/env bash
# Import the world-native fabric into an OpenHands org (idempotent).
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${OPENHANDS_API_KEY:-}" ]]; then
  echo "OPENHANDS_API_KEY is required" >&2
  exit 1
fi
export PYTHONPATH="${DIR}/plugins:${PYTHONPATH:-}"
python3 "${DIR}/scripts/import_account.py" --apply "$@"