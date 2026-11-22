#!/usr/bin/env bash
# Compare the three methods (and the unchanged MADAM-RAG reference) on the SAME first N questions
# of RAMDocs and of TriviaQA top-5, then write a markdown report.
#
#   bash scripts/run_method_comparison.sh            # N = 100
#   bash scripts/run_method_comparison.sh 20         # N = 20
#   bash scripts/run_method_comparison.sh 100 --methods agreement_gate aggregator_early_stop
#
# Methods: madam_rag (reference), agreement_gate, aggregator_early_stop, confidence_debate.
# Every method takes the first N questions of each dataset, so all see the same cases.
# Results + report: methods/gating-after-document-agent-lucas/results/<model>-limit<N>/report.md
#   (accuracy, F1, EM / misinformation, rounds, calls, input/output/total tokens, tokens vs
#   MADAM-RAG, cost, gate passes / aggregator stops / baseline stops / unknown exits).
# Rerunning resumes from saved predictions; extra arguments go to run_gating_benchmark.sh, which
# loads SILICONFLOW_API_KEY from .env and picks a safe concurrency for this machine.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
N=100
if [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; then N="$1"; shift; fi
MODEL="${SILICONFLOW_MODEL:-Qwen/Qwen3-8B}"

bash "$ROOT/scripts/run_gating_benchmark.sh" --limit "$N" --datasets ramdocs triviaqa "$@"

REPORT="$ROOT/methods/gating-after-document-agent-lucas/results/${MODEL##*/}-limit${N}/report.md"
[[ -n "${OUTPUT_DIR:-}" ]] && REPORT="$OUTPUT_DIR/report.md"
echo
echo "Report: $REPORT"
