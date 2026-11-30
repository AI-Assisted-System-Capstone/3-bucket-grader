#!/usr/bin/env bash
# Container start: train the severity model and fetch the text model the first
# time (both are kept in mounted volumes), then serve the app on port 8000.
set -euo pipefail
cd /app
if [[ ! -f severity_model/model.joblib ]]; then
  DATA="${SEVERITY_DATA_PATH:-data/LOCAL_ONLY_student_facing_candidate.parquet}"
  [[ -f "$DATA" ]] || { echo "Mount the dataset at /app/$DATA (see docker-compose.yml)." >&2; exit 1; }
  echo "Training the severity model (first start only)..."
  python severity_model.py
fi
python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')" >/dev/null
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
cd analyst_app
exec uvicorn backend.app:create_app --factory --host 0.0.0.0 --port 8000 --no-access-log
