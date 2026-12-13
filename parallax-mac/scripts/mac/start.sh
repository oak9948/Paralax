#!/bin/bash
# Start the app on an Apple Silicon Mac: http://localhost:8004
#
#   scripts/mac/start.sh
#
# Mac defaults (each one can be overridden by exporting it first):
#   TRACKING_BACKEND=sam2    SAM 3 needs CUDA; SAM 2.1 runs on the Mac GPU (MPS)
#   SAM2_MODEL_SIZE=small    `tiny` is faster, `small` tracks better
#   FRC_DEVICE               unset = MPS; `cpu` to compare against the CPU
#   Reader: the local FRC Judge (Gemma 4 on MPS) if .venv-gemma4 exists,
#   otherwise hosted TypeSafe Jev (JEV_TYPESAFE_API_TOKEN in .env).
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"

[ -x "$ROOT/.venv/bin/python" ] || { echo "Run scripts/mac/install.sh first" >&2; exit 1; }

export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"
export TRACKING_BACKEND="${TRACKING_BACKEND:-sam2}"
export SAM2_MODEL_SIZE="${SAM2_MODEL_SIZE:-small}"
export TEAM_READER="${TEAM_READER:-jev}"
export WINDOW_LABELS_LINEUP_MIN_P="${WINDOW_LABELS_LINEUP_MIN_P:-0.90}"
# Unified memory: GPU and CPU share it, so take the reader down while
# tracking, exactly as on a 24 GB NVIDIA card.
export JUDGE_PHASE_EXCLUSIVE="${JUDGE_PHASE_EXCLUSIVE:-1}"

if [ -z "${JEV_URL+x}" ]; then
  if [ -x "$ROOT/.venv-gemma4/bin/python" ]; then
    export JEV_URL="http://127.0.0.1:8105/v1/systemone"
    echo "Reader: local FRC Judge (Gemma 4 E4B on MPS, started on demand)"
  else
    export JEV_URL=""
    echo "Reader: hosted TypeSafe Jev"
    grep -qE '^JEV_TYPESAFE_API_TOKEN=[^.].+' .env 2>/dev/null \
      || echo "WARNING: no JEV_TYPESAFE_API_TOKEN in .env: robots will stay unnamed"
  fi
fi

ck="checkpoints/sam2.1_hiera_${SAM2_MODEL_SIZE}.pt"
[ -s "$ck" ] || echo "WARNING: $ck missing (run scripts/mac/install.sh): tracking falls back to Kalman"

# The app's default tracking frame rate is tuned for NVIDIA cards; on the Mac
# drop it unless asked (fewer frames = proportionally less SAM 2 time).
export SAM3_TRACK_FPS="${SAM3_TRACK_FPS:-${MAC_TRACK_FPS:-5}}"
echo "Tracker: SAM 2.1 $SAM2_MODEL_SIZE at ${SAM3_TRACK_FPS} fps on ${FRC_DEVICE:-mps}"

exec "$ROOT/web/start.sh"
