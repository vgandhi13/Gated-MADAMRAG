# Run the agreement gate on a local GPU (vLLM, Qwen3-8B)

Run from the repository root, on branch `token-efficient-madamrag-lucas`.

## Setup

- NVIDIA GPU with ≥ 24 GB of memory, Python 3.10+
- `pip install -r baselines/requirements.txt` (vllm 0.17.1, torch 2.10.0, transformers 4.57.6)
- Model: vLLM downloads `Qwen/Qwen3-8B` on first start (~16 GB). For a local copy, use
  `export MODEL_PATH=/path/Qwen3-8B`.

## Run

```bash
bash scripts/run_agreement_gate_vllm.sh
```

This runs the full test: 500 RAMDocs + 500 TriviaQA questions.

The script starts `vllm serve` and runs
`methods/gating-after-document-agent-lucas/strategies/agreement_gate.py` on RAMDocs and TriviaQA.
It stops the server when the run ends. Rerunning the same command resumes the run.
To submit it on Slurm, use `sbatch` instead of `bash`.

Results are written to `methods/gating-after-document-agent-lucas/results/Qwen3-8B-vllm/`
(`report.md`, `<dataset>/<method>/metrics.json`).

If the server runs out of GPU memory, set `MAX_MODEL_LEN=16384`.
