#!/usr/bin/env bash
# Repository-level entrypoint: preserves the existing Python E2E runners.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python3}"
exec "$python_bin" "$repo_root/scripts/run_e2e.py" "$@"
