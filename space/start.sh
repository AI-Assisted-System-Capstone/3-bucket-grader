#!/usr/bin/env bash
# Space startup: fetch the private data bundle, then serve the app on 7860.
set -euo pipefail
cd /home/user/app
BUNDLE=/home/user/bundle
python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(repo_id=os.environ["MIDAS_DATA_REPO"], repo_type="dataset",
                  token=os.environ["HF_TOKEN"], local_dir="/home/user/bundle")
PY
# Work on a copy so a restart always starts from the prepared workspace.
mkdir -p /home/user/state
cp "$BUNDLE/hosted.sqlite3" /home/user/state/hosted.sqlite3
NOTICE="Demo with the sponsor's synthetic dataset. Not a HIPAA-compliant host: never enter real patient reports here."
export MIDAS_DEMO_NOTICE="${MIDAS_DEMO_NOTICE:-$NOTICE}"
export MIDAS_DATABASE=/home/user/state/hosted.sqlite3 \
  MIDAS_SEVERITY_REPO=/home/user/app \
  MIDAS_SEVERITY_ARTIFACTS="$BUNDLE/severity_model" \
  MIDAS_DISTILBERT_ARTIFACTS="$BUNDLE/distilbert" \
  MIDAS_EVENT_TYPE_REPO="$BUNDLE/event_type" \
  MIDAS_EVENT_TYPE_ARTIFACTS="$BUNDLE/event_type/outputs/baseline" \
  MIDAS_TUTORIAL_DIR="$BUNDLE/tutorial_exports" \
  MIDAS_PUBLIC_HOST="${SPACE_HOST:-}" \
  MIDAS_MAX_PATTERN_EVENTS=20000 MIDAS_WARM_CACHE=1 \
  PYTHONPATH=/home/user/app/analyst_app HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd analyst_app
exec uvicorn backend.app:create_app --factory --host 0.0.0.0 --port 7860 --no-access-log
