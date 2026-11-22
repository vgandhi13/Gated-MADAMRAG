#!/usr/bin/env bash
# Gating / early-stop benchmark on SiliconFlow (Qwen/Qwen3-8B, no GPU needed).
#
# Runs the MADAM-RAG reference and the three methods (madam_rag, agreement_gate,
# aggregator_early_stop, confidence_debate)
# on RAMDocs and TriviaQA top-5. `--limit N` takes the first N
# questions from EACH dataset. Extra arguments go to methods/gating-after-document-agent-lucas/run_benchmark.py
# (see its --help).
#
# Examples (run from anywhere):
#   bash scripts/run_gating_benchmark.sh --limit 5                       # smoke test
#   bash scripts/run_gating_benchmark.sh                                 # full: 4 runs x (500 + 500)
#   bash scripts/run_gating_benchmark.sh --methods agreement_gate --datasets ramdocs
#   bash scripts/run_gating_benchmark.sh --max-rounds 2
#   WORKERS=4 MAX_CONCURRENCY=8 bash scripts/run_gating_benchmark.sh    # fewer parallel calls
#   OUTPUT_DIR=/some/dir bash scripts/run_gating_benchmark.sh           # custom results folder
#
# Results: methods/gating-after-document-agent-lucas/results/Qwen3-8B[-limitN]/<dataset>/<method>/
#   (manifest.json, predictions.jsonl, metrics.json), report.md, and logs/run-*.log.
#   A --limit run gets its own folder. Rerunning the same command resumes from saved predictions.
#
# SILICONFLOW_API_KEY may be exported or placed in .env at the repository root.
#
# Parallelism: requests are network-bound, so CPU is not the limit; each in-flight
# request costs a thread (~1 MB measured, 8 MB budgeted). The real limits are free
# RAM and the API's rate limit (HTTP 429, retried with backoff). Override with WORKERS / MAX_CONCURRENCY.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Lenient .env reader: accepts `KEY=value`, `KEY = value`, quotes, and hyphenated
# names (SILICON-FLOW-API-KEY becomes SILICON_FLOW_API_KEY). Values are never echoed.
if [[ -f "$ROOT/.env" ]]; then
    while IFS= read -r line || [[ -n "$line" ]]; do
        [[ "$line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_-]*)[[:space:]]*=[[:space:]]*(.*)$ ]] || continue
        name="${BASH_REMATCH[1]//-/_}"; value="${BASH_REMATCH[2]%"${BASH_REMATCH[2]##*[![:space:]]}"}"
        value="${value#[\"\']}"; value="${value%[\"\']}"
        [[ -z "${!name:-}" ]] && export "$name=$value"
    done < "$ROOT/.env"
fi
export SILICONFLOW_API_KEY="${SILICONFLOW_API_KEY:-${SILICON_FLOW_API_KEY:-}}"
: "${SILICONFLOW_API_KEY:?Set SILICONFLOW_API_KEY (export it or add it to .env)}"
MODEL="${SILICONFLOW_MODEL:-Qwen/Qwen3-8B}"
LIMIT=""
ARGS=("$@")
for i in "${!ARGS[@]}"; do
    case "${ARGS[$i]}" in
        --limit) LIMIT="-limit${ARGS[$((i + 1))]:-}" ;;
        --limit=*) LIMIT="-limit${ARGS[$i]#--limit=}" ;;
    esac
done
METHOD_DIR="$ROOT/methods/gating-after-document-agent-lucas"
OUTPUT_DIR="${OUTPUT_DIR:-$METHOD_DIR/results/${MODEL##*/}${LIMIT}}"

# --- Hardware-aware concurrency -------------------------------------------------
CORES=$(nproc)
AVAIL_MB=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
LOAD=$(awk '{print int($1 + 0.5)}' /proc/loadavg)
RESERVE_MB=1536          # always left for the OS and other services
PER_REQUEST_MB=8         # conservative per in-flight request
API_CAP=6                # 16 hit HTTP 429 constantly on SiliconFlow; 6 stays under the rate limit
BY_MEM=$(( (AVAIL_MB - RESERVE_MB - 200) / PER_REQUEST_MB ))
if (( BY_MEM < 2 )); then
    echo "Only ${AVAIL_MB} MB RAM available; free memory before running." >&2
    exit 1
fi
CONC=$(( BY_MEM < API_CAP ? BY_MEM : API_CAP ))
if (( LOAD >= CORES )); then CONC=$(( CONC / 2 > 2 ? CONC / 2 : 2 )); fi  # machine busy
MAX_CONCURRENCY="${MAX_CONCURRENCY:-$CONC}"
# Several agents of one question are in flight at once, so run half as many questions.
WORKERS="${WORKERS:-$(( MAX_CONCURRENCY / 2 > 1 ? MAX_CONCURRENCY / 2 : 1 ))}"
echo "Hardware: ${CORES} cores, ${AVAIL_MB} MB available RAM, load ${LOAD}" \
     "-> ${WORKERS} question workers, ${MAX_CONCURRENCY} max in-flight requests"

mkdir -p "$OUTPUT_DIR/logs"
LOG="$OUTPUT_DIR/logs/run-$(date +%Y%m%d-%H%M%S).log"
cd "$ROOT"
# nice keeps SSH and other services responsive on a small server.
nice -n 10 python3 -u "$METHOD_DIR/run_benchmark.py" \
    --model "$MODEL" --output-dir "$OUTPUT_DIR" \
    --workers "$WORKERS" --max-concurrency "$MAX_CONCURRENCY" "$@" 2>&1 | tee "$LOG"
