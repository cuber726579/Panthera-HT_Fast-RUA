#!/usr/bin/env bash
# Deploy / evaluate Fast-RUA on a physical HighTorque Panthera-HT 6-DoF arm.
#
# Stage 1a — Read-only hardware & camera diagnostic check (default):
#   bash examples/eval/eval_panthera_real.sh
#
# Stage 1b — Read-only live SAM3 3D perception & tabletop depth check:
#   CHECK_SAM3=1 SAM3_QUERY=marker bash examples/eval/eval_panthera_real.sh
#
# Stage 2 — Supervised minimal motion smoke test (+2 cm lift/return):
#   ALLOW_MOTION=1 SMOKE_TEST=1 bash examples/eval/eval_panthera_real.sh
#
# Stage 4 — Live closed-loop VLM episode (uses running local 4B gateway on :48710 + SAM3 on :18300):
#   ALLOW_MOTION=1 \
#   TASK_SKILL=write_blackboard_panthera \
#   TASK="Write HI 123 on the blackboard." \
#   bash examples/eval/eval_panthera_real.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
HARNESS=$ROOT/harness
# shellcheck source=_common.sh
source "$ROOT/examples/eval/_common.sh"
load_harness_env
PYTHON=${RUA_HARNESS_PYTHON:-python3}

ROBOT_CONFIG=${ROBOT_CONFIG:-$HARNESS/config/panthera.local.json}
if [[ ! -f "$ROBOT_CONFIG" ]]; then
  ROBOT_CONFIG=$HARNESS/config/panthera.example.json
fi
SETTINGS_CONFIG=${SETTINGS_CONFIG:-$HARNESS/config/panthera.settings.local.json}
if [[ ! -f "$SETTINGS_CONFIG" ]]; then
  SETTINGS_CONFIG=$HARNESS/config/panthera.settings.example.json
fi

ALLOW_MOTION=${ALLOW_MOTION:-0}
CHECK_SAM3=${CHECK_SAM3:-0}
SAM3_QUERY=${SAM3_QUERY:-marker}
SAM3_URL=${SAM3_URL:-http://127.0.0.1:18300}
SMOKE_TEST=${SMOKE_TEST:-0}
TASK_SKILL=${TASK_SKILL:-write_blackboard_panthera}
TASK=${TASK:-}
OUT_DIR=${OUT_DIR:-$ROOT/runs/eval_panthera_real}

export OPENAI_API_KEY=${OPENAI_API_KEY:-dummy}
export PYTHONPATH="$HARNESS/src${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY=${NO_PROXY:-localhost,127.0.0.1}
export no_proxy=${no_proxy:-localhost,127.0.0.1}

if [[ "$CHECK_SAM3" == "1" ]]; then
  echo "[eval_panthera_real] Running READ-ONLY SAM3 3D perception check (query='${SAM3_QUERY}', url=${SAM3_URL})."
  "$PYTHON" -u -m rua_harness.real.panthera \
    --robot-config "$ROBOT_CONFIG" \
    --check-sam3 \
    --sam3-url "$SAM3_URL" \
    --sam3-query "$SAM3_QUERY" "$@"
  exit $?
fi

if [[ "$ALLOW_MOTION" != "1" ]]; then
  echo "[eval_panthera_real] Running READ-ONLY check (set ALLOW_MOTION=1 for live robot motion)."
  "$PYTHON" -u -m rua_harness.real.panthera \
    --robot-config "$ROBOT_CONFIG" \
    --check "$@"
  exit $?
fi

if [[ "$SMOKE_TEST" == "1" ]]; then
  echo "[eval_panthera_real] Running Stage 2 supervised motion smoke test (+2 cm lift/return)."
  "$PYTHON" -u -m rua_harness.real.panthera \
    --robot-config "$ROBOT_CONFIG" \
    --allow-motion \
    --smoke-test-motion "$@"
  exit $?
fi

: "${TASK:?Set TASK to the natural-language instruction for Panthera-HT (e.g. TASK='Write HI 123 on the blackboard.')}"

# Reuse already-running local gateway (:48710) & SAM3 (:18300) if healthy; otherwise start if MODEL_PATH is set
if curl -sf --noproxy '*' --max-time 2 "${API_BASE:-http://127.0.0.1:48710/v1}" >/dev/null 2>&1 || \
   curl -sf --noproxy '*' --max-time 2 "http://127.0.0.1:48710/health" >/dev/null 2>&1; then
  API_BASE=${API_BASE:-http://127.0.0.1:48710/v1}
  MODEL=${MODEL:-fast-rua-4b-sft}
  echo "[eval_panthera_real] Reusing running local gateway at ${API_BASE} (model=${MODEL})"
else
  VLLM_GPUS=${VLLM_GPUS:-0}
  SPEC_METHOD=${SPEC_METHOD:-none}
  TEMPERATURE=${TEMPERATURE:-0.0}
  TOP_P=${TOP_P:-1.0}
  start_eval_backend_if_needed
fi

export RUA_HARNESS_API_BASE="$API_BASE"
export RUA_HARNESS_MODEL="$MODEL"
export RUA_HARNESS_SAM3_URL="$SAM3_URL"

CMD=(
  "$PYTHON" -u -m rua_harness.real.panthera
  --allow-motion
  --manual-stop
  --robot-config "$ROBOT_CONFIG"
  --config "$SETTINGS_CONFIG"
  --task "$TASK"
)
if [[ -n "$TASK_SKILL" ]]; then
  CMD+=(--task-skill "$TASK_SKILL")
fi

"${CMD[@]}" "$@"
