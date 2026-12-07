#!/usr/bin/env bash
# Command-line pattern report (no web app): themes and similar reports for one
# local export, written to analyst_app/output/.
#   ./run_local.sh --input /path/to/midas_export.xlsx [--top-k 25] [--force-tfidf]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
if [[ -x "$ROOT/../.venv/bin/python" ]]; then
  PY="$ROOT/../.venv/bin/python"
else
  PY="$(command -v python3)"
fi
export PYTHONPATH="$ROOT/src"
"$PY" "$ROOT/src/cli.py" \
  --output "$ROOT/output" \
  --query "A medication was nearly administered at the wrong dose after a barcode scanner problem." \
  "$@"
