# Gating and early stop for MADAM-RAG (Xiaofan Lu)

MADAM-RAG gives every retrieved document its own agent and debates for up to 3 rounds, so it costs about
12× Standard RAG. This folder is Xiaofan Lu's part of the project: four methods that act **after the document
agents answer** and try to spend fewer tokens than MADAM-RAG without losing accuracy. All use Qwen3-8B, temperature 0,
128 new tokens per call, max 3 rounds, on 500 RAMDocs and 500 TriviaQA (top-5 passages) questions.

**Diagrams, code walkthrough and full results:** https://claude.ai/artifact/FPpVnXCNSAAe1KjQpiM61t

## What I did

| # | Method | Idea | File |
|---|---|---|---|
| 1 | **Agreement gate** (main method) | The round-1 aggregator also answers `All Agents Agree: yes/no`. Yes → stop after round 1 (n + 1 calls). No → unchanged MADAM-RAG rounds 2–3. | `strategies/agreement_gate.py` |
| 2 | Aggregator early stop | After every round the aggregator answers `Stop Debate: yes/no`, on top of MADAM-RAG's own stop rule. | `strategies/aggregator_early_stop.py` |
| 3 | Confidence debate | From round 2, each agent keeps its answer with a quoted supporting sentence, or answers `unknown` and leaves. One aggregator call at the end. | `strategies/confidence_debate.py` |
| 4 | Gated confidence debate | Method 1's gate after round 1, then method 3's rounds. | `strategies/gated_confidence_debate.py` |

Earlier attempts (a DebateCoder-style confidence gate and a string-match agreement gate) are in `legacy/`. They were
dropped: agents rated their confidence about 95 almost every time, and exact string matching missed agreement that
was only worded differently.

## Main results

Agreement gate against MADAM-RAG, both run on vLLM (`results/Qwen3-8B-vllm/`):

| Dataset | Method | Acc | F1 | Debate % | Tokens / question | Cost vs MADAM-RAG |
|---|---|---:|---:|---:|---:|---:|
| RAMDocs | MADAM-RAG | 26.8 | 62.1 | 100 | 11,724 | 100% |
| RAMDocs | Agreement gate | 27.4 | 62.0 | 94.8 | 11,590 | 98.9% |
| TriviaQA | MADAM-RAG | 75.2 | 80.2 | 100 | 9,563 | 100% |
| TriviaQA | Agreement gate | 74.8 | 80.5 | 51.4 | 7,135 | 74.6% |

- The gate keeps MADAM-RAG's accuracy. It saves 25% of tokens on TriviaQA, where agents often agree, and about 1% on
  RAMDocs, which is built around conflicting documents.
- It stops on the right questions. On TriviaQA, questions where it stopped after round 1 score 88.9%, and questions
  sent to debate score 61.5%.
- Methods 1–4 were also run through the SiliconFlow API (`results/Qwen3-8B-limit500/`). There, confidence debate
  beat MADAM-RAG on the same backend by 3.4 points on RAMDocs (23.4 → 26.8%) and 1.2 points on TriviaQA
  (73.2 → 74.4%), with 23% and 14% fewer tokens.

## Layout

```
run_benchmark.py   runner for any subset of methods and datasets; writes results/<run>/report.md
strategies/        one script per method, plus madam_rag.py (unchanged MADAM-RAG as the reference)
shared/            madam.py (rounds, prompts, parsing), drivers.py (control flow of every method),
                   harness.py (resumable eval + metrics), llm.py (API / vLLM client), report.py
tests/             offline tests with a fake LLM
legacy/            earlier scripts; results/legacy/ holds their results
results/           Qwen3-8B-vllm/ (vLLM), Qwen3-8B-limit500/ (API, 500 questions), Qwen3-8B-limit100/
```

Unchanged MADAM-RAG prompts are imported from `baselines/MADAMRAG/run_madam_rag.py`, not copied. The only new
prompt text is `decision_aggregator_prompt` (with `AGREE` or `STOP`) and `UNKNOWN_SUFFIX` in `shared/madam.py`.

## Run

From the repository root:

```bash
# agreement gate on a local GPU with vLLM (also works as an sbatch job)
bash scripts/run_agreement_gate_vllm.sh --limit 5

# all four methods through the SiliconFlow API (needs SILICONFLOW_API_KEY in the env or the repo-root .env)
bash scripts/run_method_comparison.sh 5          # smoke test on 5 questions
bash scripts/run_gating_benchmark.sh --methods agreement_gate --datasets ramdocs

python3 methods/gating-after-document-agent-lucas/run_benchmark.py --help
python3 methods/gating-after-document-agent-lucas/tests/test_strategies.py
```

Each run writes `manifest.json`, `predictions.jsonl` (per-round answers, aggregation, tokens of every call) and
`metrics.json` under `results/<model>[-limitN]/<dataset>/<method>/`, and a `report.md` per run folder. Reruns resume
from the checkpoint. More: [docs/run_agreement_gate_vllm.md](../../docs/run_agreement_gate_vllm.md),
[SILICONFLOW_NOTES.md](SILICONFLOW_NOTES.md).
