# Legacy scripts (archived)

Kept only so `results/legacy/` stays reproducible. Superseded by `../strategies/` and `../run_benchmark.py`.

- `run_debate_gating.py`: confidence-gated debate with its own prompts (answer / evidence / confidence, fuse call). Re-checks the gate after every round, so it is an **early stop**, and it is not the MADAM-RAG pipeline. Produced `results/legacy/Qwen3-8B*`. Design notes: `README_debate_gating.md`.
- `agreement_gate_v1.py`: aggregator consensus rule checked every round, plus the original stability rule. An **early stop** (hybrid). Produced `results/legacy/agreement_gate_v1*`.

Their default output folders still point at the old `DebateGating/results/`; pass `--output-dir` if you rerun them.
- `confidence_gate_v2.py`, `confidence_early_stop_v2.py`: the 2026-11-15 confidence methods (mean agent confidence ≥ τ as a gate / as an early stop). Replaced on 2026-11-21 by `strategies/confidence_debate.py` (agents answering `unknown` leave the debate). They no longer run: the confidence-threshold helpers they called were removed from `shared/`.
