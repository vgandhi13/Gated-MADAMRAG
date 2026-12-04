# MADAM-RAG gating / early-stop results

Model `Qwen/Qwen3-8B`, max 3 rounds, temperature 0.0, max 128 new tokens. Folder `Qwen3-8B-vllm`, generated 2026-12-02 07:39.

## ramdocs

500 questions, the same for every method.

| Method | Acc | F1 | Misinfo ↓ | Format ok | Rounds | LLM calls | Input tok | Output tok | Total tok | Tokens vs MADAM-RAG | Cost (USD, all) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Agreement gate | 27.4% | 0.620 | 18.8% | 100% | 2.54 | 16.4 | 9,967 | 1,624 | 11,590 | - | 0.3477 |

Tokens and calls are means per question. Cost is the total over all questions.

### How each run stopped

| Method | Stopped after round 1 | Gate passed | Aggregator stop | Baseline stop (bs) | All agents unknown | Reached max rounds | Agent exits / question |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Agreement gate | 26 (5%) | 26 (5%) | - | 277 (55%) | - | 197 (39%) | - |

- **Gate passed**: methods 1 and 4 found all agents agreeing after round 1 and stopped there (n + 1 calls). Otherwise method 1 ran the original MADAM-RAG rounds 2-3 and method 4 the confidence rounds.
- **Aggregator stop**: method 2's aggregator said `Stop Debate: yes`.
- **Baseline stop (bs)**: MADAM-RAG's own rule, no agent changed its answer since the previous round (method 3: `unknown` counts as an answer).
- **Agent exits**: method 3 / 4 agents that answered `unknown` and left the debate.

## triviaqa

500 questions, the same for every method.

| Method | Acc | F1 | EM | Format ok | Rounds | LLM calls | Input tok | Output tok | Total tok | Tokens vs MADAM-RAG | Cost (USD, all) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Agreement gate | 74.8% | 0.805 | 83.6% | 100% | 1.97 | 11.5 | 5,981 | 1,153 | 7,135 | - | 0.2140 |

Tokens and calls are means per question. Cost is the total over all questions.

### How each run stopped

| Method | Stopped after round 1 | Gate passed | Aggregator stop | Baseline stop (bs) | All agents unknown | Reached max rounds | Agent exits / question |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Agreement gate | 243 (49%) | 243 (49%) | - | 184 (37%) | - | 73 (15%) | - |

- **Gate passed**: methods 1 and 4 found all agents agreeing after round 1 and stopped there (n + 1 calls). Otherwise method 1 ran the original MADAM-RAG rounds 2-3 and method 4 the confidence rounds.
- **Aggregator stop**: method 2's aggregator said `Stop Debate: yes`.
- **Baseline stop (bs)**: MADAM-RAG's own rule, no agent changed its answer since the previous round (method 3: `unknown` counts as an answer).
- **Agent exits**: method 3 / 4 agents that answered `unknown` and left the debate.

