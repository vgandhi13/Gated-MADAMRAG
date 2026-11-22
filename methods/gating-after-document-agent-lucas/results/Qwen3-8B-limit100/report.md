# MADAM-RAG gating / early-stop results

Model `Qwen/Qwen3-8B`, max 3 rounds, temperature 0.0, max 128 new tokens. Folder `Qwen3-8B-limit100`, generated 2026-11-21 14:20.

## ramdocs

100 questions, the same for every method.

| Method | Acc | F1 | Misinfo ↓ | Format ok | Rounds | LLM calls | Input tok | Output tok | Total tok | Tokens vs MADAM-RAG | Cost (USD, all) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MADAM-RAG (reference) | 48.0% | 0.640 | 19.0% | 100% | 2.74 | 12.3 | 6,245 | 1,254 | 7,499 | - | 0.0450 |
| 1. Agreement gate | 47.0% | 0.637 | 19.0% | 100% | 2.56 | 11.8 | 6,107 | 1,207 | 7,314 | -2% | 0.0439 |
| 2. Aggregator early stop | 43.0% | 0.618 | 20.0% | 99% | 1.98 | 9.3 | 4,530 | 924 | 5,454 | -27% | 0.0327 |
| 3. Confidence debate | 44.0% | 0.572 | 23.0% | 100% | 2.70 | 10.2 | 5,035 | 884 | 5,919 | -21% | 0.0355 |

Tokens and calls are means per question. Cost is the total over all questions.

### How each run stopped

| Method | Stopped after round 1 | Gate passed | Aggregator stop | Baseline stop (bs) | All agents unknown | Reached max rounds | Agent exits / question |
|---|---:|---:|---:|---:|---:|---:|---:|
| MADAM-RAG (reference) | 0 | - | - | 64 (64%) | - | 36 (36%) | - |
| 1. Agreement gate | 14 (14%) | 14 (14%) | - | 51 (51%) | - | 35 (35%) | - |
| 2. Aggregator early stop | 25 (25%) | - | 74 (74%) | 18 (18%) | - | 8 (8%) | - |
| 3. Confidence debate | 0 | - | - | 60 (60%) | 18 (18%) | 22 (22%) | 1.26 |

- **Gate passed**: method 1 found all agents agreeing after round 1 and stopped there (n + 1 calls). Otherwise it ran the original MADAM-RAG rounds 2-3.
- **Aggregator stop**: method 2's aggregator said `Stop Debate: yes`.
- **Baseline stop (bs)**: MADAM-RAG's own rule, no agent changed its answer since the previous round (method 3: `unknown` counts as an answer).
- **Agent exits**: method 3 agents that answered `unknown` and left the debate.

## triviaqa

98 questions, the same for every method. Left out because the API refused them for at least one method: `bt_2646`, `qf_270`.

| Method | Acc | F1 | EM | Format ok | Rounds | LLM calls | Input tok | Output tok | Total tok | Tokens vs MADAM-RAG | Cost (USD, all) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MADAM-RAG (reference) | 80.6% | 0.861 | 88.8% | 100% | 2.62 | 14.8 | 8,055 | 1,517 | 9,572 | - | 0.0563 |
| 1. Agreement gate | 79.6% | 0.857 | 88.8% | 100% | 2.03 | 11.8 | 6,261 | 1,201 | 7,461 | -22% | 0.0439 |
| 2. Aggregator early stop | 74.5% | 0.846 | 90.8% | 100% | 1.37 | 8.2 | 3,739 | 782 | 4,522 | -53% | 0.0266 |
| 3. Confidence debate | 82.7% | 0.867 | 88.8% | 100% | 2.61 | 13.6 | 7,304 | 1,149 | 8,453 | -12% | 0.0497 |

Tokens and calls are means per question. Cost is the total over all questions.

### How each run stopped

| Method | Stopped after round 1 | Gate passed | Aggregator stop | Baseline stop (bs) | All agents unknown | Reached max rounds | Agent exits / question |
|---|---:|---:|---:|---:|---:|---:|---:|
| MADAM-RAG (reference) | 0 | - | - | 87 (89%) | - | 11 (11%) | - |
| 1. Agreement gate | 46 (47%) | 46 (47%) | - | 41 (42%) | - | 11 (11%) | - |
| 2. Aggregator early stop | 68 (69%) | - | 95 (97%) | 1 (1%) | - | 2 (2%) | - |
| 3. Confidence debate | 0 | - | - | 80 (82%) | 7 (7%) | 11 (11%) | 0.60 |

- **Gate passed**: method 1 found all agents agreeing after round 1 and stopped there (n + 1 calls). Otherwise it ran the original MADAM-RAG rounds 2-3.
- **Aggregator stop**: method 2's aggregator said `Stop Debate: yes`.
- **Baseline stop (bs)**: MADAM-RAG's own rule, no agent changed its answer since the previous round (method 3: `unknown` counts as an answer).
- **Agent exits**: method 3 agents that answered `unknown` and left the debate.

