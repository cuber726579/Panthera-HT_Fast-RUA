#!/usr/bin/env bash
# Manage the local Fast-RUA 4B + SAM3 + Gateway inference stack on Deploy (RTX 5060 Ti 16 GB).
#
# Usage:
#   bash scripts/panthera_local_4b_server.sh start
#   bash scripts/panthera_local_4b_server.sh status
#   bash scripts/panthera_local_4b_server.sh stop
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
[[ -f "$ROOT/harness/config/env.sh" ]] && source "$ROOT/harness/config/env.sh"

CMD="${1:-status}"
SAM3_PORT="${SAM3_PORT:-18300}"
VLLM_PORT="${VLLM_PORT:-18080}"
GW_PORT="${GW_PORT:-48710}"
GPU_ID="${GPU_ID:-0}"

MODEL_PATH="${MODEL_PATH:-${LOCAL_4B_MODEL_PATH:-/home/sunteng/modelscope/Fast-RUA-4B-SFT}}"
SERVED_NAME="${SERVED_NAME:-fast-rua-4b-sft}"
SAM3_CHECKPOINT_PATH="${SAM3_CHECKPOINT_PATH:-/home/sunteng/modelscope/sam3/sam3.pt}"
SAM3_PYTHON="${SAM3_PYTHON:-/home/sunteng/miniconda/envs/fastrua/bin/python}"
VLLM_PYTHON="${VLLM_PYTHON:-/home/sunteng/miniconda/envs/fastrua-vllm/bin/python}"

# Tuned for co-hosting SAM3 (~3.5 GiB) + Fast-RUA-4B-SFT on RTX 5060 Ti 16 GB
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.75}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
MAX_IMAGES="${MAX_IMAGES:-16}"
QUANTIZATION="${QUANTIZATION:-}"  # set to "fp8" if extra KV cache headroom is needed

LOG_DIR="${LOG_DIR:-$ROOT/runs/local_4b_server}"
mkdir -p "$LOG_DIR"
VLLM_PID_FILE="$LOG_DIR/vllm.pid"
GW_PID_FILE="$LOG_DIR/gateway.pid"

_http_ok() {
  curl -sf --noproxy '*' --max-time 2 "$1" >/dev/null 2>&1
}

_pid_alive() {
  [[ -f "$1" ]] && kill -0 "$(cat "$1")" 2>/dev/null
}

start_all() {
  echo "[local-4b] 1/3 Checking SAM3 service on :${SAM3_PORT}..."
  if _http_ok "http://127.0.0.1:${SAM3_PORT}/health"; then
    echo "[local-4b] SAM3 already healthy on :${SAM3_PORT}"
  else
    SAM3_PYTHON="$SAM3_PYTHON" \
    SAM3_CHECKPOINT_PATH="$SAM3_CHECKPOINT_PATH" \
      bash "$ROOT/harness/scripts/sam3_service.sh" start "$GPU_ID" "$SAM3_PORT"
  fi

  echo "[local-4b] 2/3 Checking vLLM (${SERVED_NAME}) on :${VLLM_PORT}..."
  if _http_ok "http://127.0.0.1:${VLLM_PORT}/v1/models"; then
    echo "[local-4b] vLLM already healthy on :${VLLM_PORT}"
  else
    EXTRA_VLLM_ARGS=(--enforce-eager)
    if [[ -n "$QUANTIZATION" ]]; then
      EXTRA_VLLM_ARGS+=(--quantization "$QUANTIZATION")
    fi
    nohup env \
      CUDA_VISIBLE_DEVICES="$GPU_ID" \
      VLLM_USE_FLASHINFER_SAMPLER=0 \
      MODEL_PATH="$MODEL_PATH" \
      SERVED_NAME="$SERVED_NAME" \
      HOST=127.0.0.1 \
      PORT="$VLLM_PORT" \
      TP_SIZE=1 \
      SPEC_METHOD=none \
      GPU_MEM_UTIL="$GPU_MEM_UTIL" \
      MAX_MODEL_LEN="$MAX_MODEL_LEN" \
      MAX_NUM_SEQS="$MAX_NUM_SEQS" \
      MAX_NUM_BATCHED_TOKENS="$MAX_NUM_BATCHED_TOKENS" \
      MAX_IMAGES="$MAX_IMAGES" \
      MAX_NEW_TOKENS=2048 \
      TEMPERATURE=0.0 \
      TOP_P=1.0 \
      ENABLE_THINKING=false \
      PYTHON_BIN="$VLLM_PYTHON" \
      bash "$ROOT/serving/serve_vllm.sh" "${EXTRA_VLLM_ARGS[@]}" \
      > "$LOG_DIR/vllm.log" 2>&1 < /dev/null &
    echo $! > "$VLLM_PID_FILE"
    echo "[local-4b] Started vLLM pid=$(cat "$VLLM_PID_FILE") (log: $LOG_DIR/vllm.log), waiting..."
    for i in $(seq 1 120); do
      if ! _pid_alive "$VLLM_PID_FILE"; then
        echo "[local-4b] ERROR: vLLM exited early. Tail of $LOG_DIR/vllm.log:" >&2
        tail -n 60 "$LOG_DIR/vllm.log" >&2
        exit 1
      fi
      if _http_ok "http://127.0.0.1:${VLLM_PORT}/v1/models"; then
        echo "[local-4b] vLLM ready in $((i * 2))s!"
        break
      fi
      sleep 2
    done
    if ! _http_ok "http://127.0.0.1:${VLLM_PORT}/v1/models"; then
      echo "[local-4b] ERROR: vLLM timed out waiting for /v1/models" >&2
      tail -n 40 "$LOG_DIR/vllm.log" >&2
      exit 1
    fi
  fi

  echo "[local-4b] 3/3 Checking local_gateway.py on :${GW_PORT}..."
  if _http_ok "http://127.0.0.1:${GW_PORT}/health"; then
    echo "[local-4b] Gateway already healthy on :${GW_PORT}"
  else
    nohup "$VLLM_PYTHON" -u "$ROOT/serving/local_gateway.py" \
      --host 127.0.0.1 \
      --port "$GW_PORT" \
      --model "$SERVED_NAME" \
      --upstream "http://127.0.0.1:${VLLM_PORT}/v1/chat/completions" \
      --records-dir "$LOG_DIR/gateway_records" \
      --temperature "${TEMPERATURE:-0.35}" \
      --top-p "${TOP_P:-0.9}" \
      > "$LOG_DIR/gateway.log" 2>&1 < /dev/null &
    echo $! > "$GW_PID_FILE"
    for _ in $(seq 1 30); do
      if _http_ok "http://127.0.0.1:${GW_PORT}/health"; then
        echo "[local-4b] Gateway ready on :${GW_PORT} -> :${VLLM_PORT} (model=${SERVED_NAME})"
        break
      fi
      sleep 1
    done
    if ! _http_ok "http://127.0.0.1:${GW_PORT}/health"; then
      echo "[local-4b] ERROR: Gateway failed to start" >&2
      cat "$LOG_DIR/gateway.log" >&2
      exit 1
    fi
  fi
  status_all
}

stop_all() {
  for pf in "$GW_PID_FILE" "$VLLM_PID_FILE"; do
    if _pid_alive "$pf"; then
      kill "$(cat "$pf")" 2>/dev/null || true
      sleep 1
      kill -9 "$(cat "$pf")" 2>/dev/null || true
    fi
    rm -f "$pf"
  done
  bash "$ROOT/harness/scripts/sam3_service.sh" stop "$SAM3_PORT" || true
  echo "[local-4b] Stopped gateway, vLLM, and SAM3."
}

status_all() {
  echo "=== Local Fast-RUA 4B Stack Status ==="
  printf "SAM3    (:%s): %s\n" "$SAM3_PORT" "$(_http_ok "http://127.0.0.1:${SAM3_PORT}/health" && echo READY || echo DOWN)"
  printf "vLLM    (:%s): %s\n" "$VLLM_PORT" "$(_http_ok "http://127.0.0.1:${VLLM_PORT}/v1/models" && echo READY || echo DOWN)"
  printf "Gateway (:%s): %s\n" "$GW_PORT" "$(_http_ok "http://127.0.0.1:${GW_PORT}/health" && echo READY || echo DOWN)"
  nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
}

case "$CMD" in
  start) start_all ;;
  stop) stop_all ;;
  restart) stop_all; start_all ;;
  status) status_all ;;
  *) echo "Usage: $0 {start|stop|restart|status}" >&2; exit 2 ;;
esac
