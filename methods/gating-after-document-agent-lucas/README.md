# Gating and early stop for MADAM-RAG

Four ways to spend fewer tokens than MADAM-RAG (max 3 rounds each), plus `strategies/madam_rag.py`, the unchanged
MADAM-RAG run through the same API, as the reference. Code ↔ diagram walkthrough:
https://claude.ai/artifact/FPpVnXCNSAAe1KjQpiM61t 
[Four methods, diagram + code](https://claude.ai/artifact/6L3ByB2n56zE83bbHg4nAt) (source: `docs/three_methods.html`, rebuild with `python3 docs/build_three_methods.py`).

| # | Method | What changes | When it stops |
|---|---|---|---|
| 1 | `strategies/agreement_gate.py` | **Round-1 aggregator prompt swapped** for the agreement aggregator: one output format, `All Correct Answers: []. All Agents Agree: {yes or no}. Explanation: {}.` | yes → stop after round 1; no → original MADAM-RAG rounds 2-3 (original "answers unchanged" stop) |
| 2 | `strategies/aggregator_early_stop.py` | **Aggregator involved in stopping**: every round the aggregator prompt is the stop aggregator, one output format `All Correct Answers: []. Stop Debate: {yes or no}. Explanation: {}.` (yes e.g. when all agents agree or every answer is valid). MADAM-RAG's own stop (bs) is kept | bs (no agent changed its answer) **or** aggregator says stop, or round 3 |
| 3 | `strategies/confidence_debate.py` | **Debate agent v2** (rounds ≥ 2): sees peers, keeps the original `Answer: {}. Explanation: {}.` format: either an answer + the sentence of its document that supports it, or `unknown` = leaves the debate (no more calls) — only when its **own** document is irrelevant or lacks the answer (other agents' answers are never a reason; fixed 2026-11-22). No confidence score. Aggregator runs **once, at the end** | all agents unknown, or no answer changed (unknown counts as an answer), or round 3 |
| 4 | `strategies/gated_confidence_debate.py` | Method 1's **agreement gate** after round 1, then method 3's **confidence rounds** instead of the original MADAM-RAG rounds | agree after round 1 (n + 1 calls); otherwise as method 3 |

A *round* = every still-active document agent answers once. Unchanged MADAM-RAG prompts are loaded from
`baselines/MADAMRAG/run_madam_rag.py`, not copied; the only new prompt text is `decision_aggregator_prompt` (with `AGREE` for methods 1 and 4, `STOP` for
method 2) and `UNKNOWN_SUFFIX` (methods 3 and 4) in `shared/madam.py`. Control flow for all of them lives in `shared/drivers.py`.

## Layout

```
run_benchmark.py        runner for any subset of methods/datasets, writes results/<run>/report.md
strategies/             one script per method + madam_rag reference (kind + signal + a call into shared/drivers.py)
shared/                 madam.py (rounds, prompts, parsing), drivers.py (the control flows),
                        harness.py (resumable eval + metrics), llm.py (SiliconFlow client), report.py
tests/                  offline tests (fake LLM, no API)
legacy/                 earlier scripts (incl. the 11-15 confidence gate / early stop) + old README
results/legacy/         results produced by the legacy scripts
assets/                 figures
```

## Run

```bash
bash scripts/run_method_comparison.sh                               # same 100 questions per dataset, all methods + report
bash scripts/run_method_comparison.sh 5                             # smoke test
bash scripts/run_gating_benchmark.sh --limit 5                      # same, lower-level script
bash scripts/run_gating_benchmark.sh --methods agreement_gate --datasets ramdocs
python3 methods/gating-after-document-agent-lucas/run_benchmark.py --help
python3 methods/gating-after-document-agent-lucas/tests/test_strategies.py
```

Needs `SILICONFLOW_API_KEY` (exported or in the repo-root `.env`). Each run writes `manifest.json`, `predictions.jsonl`
(per-round answers, active / exited agents, aggregation, every call's tokens) and `metrics.json` (accuracy, F1, mean rounds,
calls, tokens, `stop_round1_rate`, `stop_reasons`, `rounds_histogram`, cost) under `results/<model>[-limitN]/<dataset>/<method>/`, and `report.md` in `results/<model>[-limitN]/`: accuracy, F1, EM /
misinformation, tokens (and vs MADAM-RAG), cost, and how each run stopped (gate passed, aggregator stop, bs, unknown, max).
Rerunning resumes from the checkpoint. See [SILICONFLOW_NOTES.md](SILICONFLOW_NOTES.md) for rate-limit settings.

**Local GPU (vLLM) instead of the API:** `bash scripts/run_agreement_gate_vllm.sh --limit 5` starts `vllm serve` with Qwen3-8B and runs `agreement_gate` through it (`LLM_BACKEND=vllm`, results in `results/Qwen3-8B-vllm[-limitN]/`). Full instructions: [docs/run_agreement_gate_vllm.md](../../docs/run_agreement_gate_vllm.md).
