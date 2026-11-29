#!/usr/bin/env bash
#SBATCH --job-name=agreement-gate-vllm
#SBATCH --partition=gpu,gpu-highvram,gpu-preempt-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=l4|l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=logs/agreement-gate-vllm-%j.log
# Run methods/gating-after-document-agent-lucas/strategies/agreement_gate.py on a local GPU:
# starts `vllm serve` with Qwen3-8B, waits until it is healthy, runs the benchmark through the
# OpenAI-compatible endpoint (LLM_BACKEND=vllm), then stops the server.
# Works with plain `bash` (any machine with an NVIDIA GPU) or `sbatch` (the #SBATCH lines).
#
#   bash scripts/run_agreement_gate_vllm.sh --limit 5                  # smoke test
#   bash scripts/run_agreement_gate_vllm.sh --limit 100                # same 100 questions as the API run
#   bash scripts/run_agreement_gate_vllm.sh                            # all 500 + 500
#   bash scripts/run_agreement_gate_vllm.sh --methods agreement_gate madam_rag --limit 100
#   sbatch scripts/run_agreement_gate_vllm.sh --limit 100
#
# Extra arguments go to run_benchmark.py (default --methods agreement_gate, both datasets).
# Environment overrides (all optional):
#   MODEL_PATH        HF id or local checkpoint dir (default $GATED_MODEL, else Qwen/Qwen3-8B)
#   SERVED_NAME       model name recorded in results (default Qwen/Qwen3-8B)
#   PORT              vLLM port (default 8000)
#   GPU_MEM_UTIL      --gpu-memory-utilization (default 0.90)
#   MAX_MODEL_LEN     context length (default 24576, as the local baselines)
#   WORKERS / MAX_CONCURRENCY   questions in parallel / in-flight requests (default 16 / 64)
#   SKIP_SERVER=1     use an already running server at http://localhost:$PORT/v1
#   OUTPUT_DIR        results folder (default results/Qwen3-8B-vllm[-limitN])
set -euo pipefail
ROOT="$(cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/..}" && pwd)"
[[ -f "$ROOT/baselines/env.sh" ]] && source "$ROOT/baselines/env.sh"   # optional cluster paths/venv
METHOD_DIR="$ROOT/methods/gating-after-document-agent-lucas"

MODEL_PATH="${MODEL_PATH:-${GATED_MODEL:-Qwen/Qwen3-8B}}"
SERVED_NAME="${SERVED_NAME:-Qwen/Qwen3-8B}"
PORT="${PORT:-8000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-24576}"
WORKERS="${WORKERS:-16}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-64}"
export LLM_BACKEND=vllm
export LLM_BASE_URL="http://localhost:${PORT}/v1"

ARGS=("$@")
HAS_METHODS=0; LIMIT=""
for i in "${!ARGS[@]}"; do
    case "${ARGS[$i]}" in
        --methods|--methods=*) HAS_METHODS=1 ;;
        --limit) LIMIT="-limit${ARGS[$((i + 1))]:-}" ;;
        --limit=*) LIMIT="-limit${ARGS[$i]#--limit=}" ;;
    esac
done
(( HAS_METHODS )) || ARGS=(--methods agreement_gate "${ARGS[@]}")
OUTPUT_DIR="${OUTPUT_DIR:-$METHOD_DIR/results/${SERVED_NAME##*/}-vllm${LIMIT}}"
mkdir -p "$OUTPUT_DIR/logs"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG="$OUTPUT_DIR/logs/run-$STAMP.log"
SERVER_LOG="$OUTPUT_DIR/logs/vllm-server-$STAMP.log"

command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

SERVER_PID=""
cleanup() { [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null && wait "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

if [[ "${SKIP_SERVER:-0}" != 1 ]]; then
    command -v vllm >/dev/null || { echo "vllm not found; pip install -r baselines/requirements.txt" >&2; exit 1; }
    echo "Starting vLLM: $MODEL_PATH as $SERVED_NAME on port $PORT (log: $SERVER_LOG)"
    # Greedy, bf16, seed 42, no model generation_config overrides: same settings as baselines/inference.py.
    vllm serve "$MODEL_PATH" \
        --served-model-name "$SERVED_NAME" \
        --dtype bfloat16 --seed 42 \
        --max-model-len "$MAX_MODEL_LEN" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" \
        --enable-prefix-caching \
        --generation-config vllm \
        --host 127.0.0.1 --port "$PORT" >"$SERVER_LOG" 2>&1 &
    SERVER_PID=$!
fi

echo -n "Waiting for http://localhost:$PORT/health "
for _ in $(seq 1 180); do                       # up to 15 min (first run downloads ~16 GB)
    if curl -sf "http://localhost:$PORT/health" >/dev/null; then echo " ok"; break; fi
    if [[ -n "$SERVER_PID" ]] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo; echo "vLLM server exited; last lines of $SERVER_LOG:" >&2; tail -n 40 "$SERVER_LOG" >&2; exit 1
    fi
    echo -n "."; sleep 5
done
curl -sf "http://localhost:$PORT/health" >/dev/null || { echo; echo "vLLM not healthy after 15 min" >&2; exit 1; }

cd "$ROOT"
python3 -u "$METHOD_DIR/run_benchmark.py" \
    --model "$SERVED_NAME" --output-dir "$OUTPUT_DIR" \
    --workers "$WORKERS" --max-concurrency "$MAX_CONCURRENCY" "${ARGS[@]}" 2>&1 | tee "$LOG"
