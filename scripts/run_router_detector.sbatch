#!/usr/bin/env bash
#SBATCH --job-name=gated-router-detector
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram
#SBATCH --gres=gpu:1
# Any >=40 GB BF16-capable GPU (~30 GB needed for a 9B BF16 model + cache). No H100:
# on SM90 vLLM JIT-compiles a FlashInfer GDN kernel for Qwen3.5, which needs nvcc.
#SBATCH --constraint=l40s|a40|a100
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=logs/router-detector-%j.log
# Usage: sbatch scripts/run_router_detector.sbatch --detector {yesno,reason,clef} \
#            --output-dir $GATED_WORK/results/router-YYYYMMDD [--model PATH] [--limit N]
# Clef runs in $GATED_CLEF_ENV with --model $GATED_CLEF_MODEL; others use $GATED_ENV.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/baselines/env.sh"
mkdir -p "$TMPDIR"
export HF_HUB_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/torch-inductor"
cd "$GATED_ROOT"
hostname; date
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
PY=python
if [[ " $* " == *" --detector clef "* ]]; then
    PY="$GATED_CLEF_ENV/bin/python"
fi
which "$PY"; "$PY" --version
"$PY" -u -m router.run_detector "$@"
