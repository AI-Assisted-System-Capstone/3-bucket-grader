#!/usr/bin/env bash
# Cloud Run startup: the private bucket is mounted read-only at /bundle.
# The database is copied to local disk so the demo can save decisions; a new
# instance always starts again from the prepared workspace.
set -euo pipefail
cd /home/user/app
BUNDLE=/bundle
mkdir -p /tmp/state
cp "$BUNDLE/hosted.sqlite3" /tmp/state/hosted.sqlite3
NOTICE="Demo with the sponsor's synthetic dataset. This demo is not set up for real patient data: never enter real reports here."
export MIDAS_DEMO_NOTICE="${MIDAS_DEMO_NOTICE:-$NOTICE}"
export MIDAS_DATABASE=/tmp/state/hosted.sqlite3 \
  MIDAS_SEVERITY_REPO=/home/user/app \
  MIDAS_SEVERITY_ARTIFACTS="$BUNDLE/severity_model" \
  MIDAS_DISTILBERT_ARTIFACTS="$BUNDLE/distilbert" \
  MIDAS_EVENT_TYPE_REPO="$BUNDLE/event_type" \
  MIDAS_EVENT_TYPE_ARTIFACTS="$BUNDLE/event_type/outputs/baseline" \
  MIDAS_TUTORIAL_DIR="$BUNDLE/tutorial_exports" \
  MIDAS_MAX_PATTERN_EVENTS=20000 MIDAS_WARM_CACHE=1 \
  PYTHONPATH=/home/user/app/analyst_app HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd analyst_app
exec uvicorn backend.app:create_app --factory --host 0.0.0.0 --port "${PORT:-8080}" --no-access-log
