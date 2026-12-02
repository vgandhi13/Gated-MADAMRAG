#!/usr/bin/env bash
#SBATCH --job-name=gated-clef-setup
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=logs/clef-setup-%j.log
# Separate environment for Clef-flash, which needs transformers 5.x / torch 2.11.
# The baseline environment ($GATED_ENV) is not modified.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/baselines/env.sh"
: "${GATED_CLEF_ENV:=$GATED_WORK/clef_env}"
: "${GATED_CLEF_MODEL:?set GATED_CLEF_MODEL in local/env.local.sh}"
hostname; date
mkdir -p "$TMPDIR"
if [[ ! -x "$GATED_CLEF_ENV/bin/python" ]]; then
    /usr/bin/python3.12 -m venv "$GATED_CLEF_ENV"
fi
PY="$GATED_CLEF_ENV/bin/python"
"$PY" --version
"$PY" -m pip install --upgrade pip
"$PY" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.11.*' torchvision
"$PY" -m pip install -r "$GATED_ROOT/router/requirements-clef.txt"
"$PY" -m pip check
"$PY" -m pip freeze > "$GATED_WORK/requirements.clef.installed.txt"
"$PY" - <<'PY'
import os, sys, transformers, torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration  # noqa: F401
p = os.environ['GATED_CLEF_MODEL']
sys.path.insert(0, p)
import joint_schema_model as j
proc = AutoProcessor.from_pretrained(p)
rec = j.encode_record(proc.tokenizer, {'state': {'q': 'test'}, 'questions': {
    'conflict': {'type': 'noul', 'instructions': 'Is this a test?'}}}, processor=proc)
print('torch', torch.__version__, 'transformers', transformers.__version__)
print('noul options:', rec.questions[0].option_ids, 'tokens:', len(rec.input_ids))
PY
echo 'Clef setup completed.'
