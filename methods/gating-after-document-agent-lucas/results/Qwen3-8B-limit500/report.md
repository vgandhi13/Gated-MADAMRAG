# MADAM-RAG gating / early-stop results

Model `Qwen/Qwen3-8B`, max 3 rounds, temperature 0.0, max 128 new tokens. Folder `Qwen3-8B-limit500`, generated 2026-11-29 06:24.

## ramdocs

499 questions, the same for every method. Left out because the API refused them for at least one method: `ramdocs:0141`.

| Method | Acc | F1 | Misinfo ↓ | Format ok | Rounds | LLM calls | Input tok | Output tok | Total tok | Tokens vs MADAM-RAG | Cost (USD, all) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MADAM-RAG (reference) | 23.4% | 0.581 | 14.6% | 100% | 2.81 | 18.2 | 11,907 | 1,900 | 13,806 | - | 0.4134 |
| 1. Agreement gate | 23.0% | 0.581 | 14.0% | 100% | 2.76 | 18.1 | 11,893 | 1,882 | 13,776 | -0% | 0.4124 |
| 2. Aggregator early stop | 24.8% | 0.587 | 15.0% | 100% | 2.45 | 16.4 | 10,602 | 1,680 | 12,283 | -11% | 0.3677 |
| 3. Confidence debate | 26.9% | 0.625 | 19.6% | 100% | 2.81 | 16.2 | 9,472 | 1,200 | 10,672 | -23% | 0.3195 |
| 4. Gated confidence debate | 27.3% | 0.625 | 19.8% | 100% | 2.77 | 17.1 | 10,347 | 1,316 | 11,663 | -16% | 0.3492 |

Tokens and calls are means per question. Cost is the total over all questions.

### How each run stopped

| Method | Stopped after round 1 | Gate passed | Aggregator stop | Baseline stop (bs) | All agents unknown | Reached max rounds | Agent exits / question |
|---|---:|---:|---:|---:|---:|---:|---:|
| MADAM-RAG (reference) | 0 | - | - | 211 (42%) | - | 288 (58%) | - |
| 1. Agreement gate | 17 (3%) | 17 (3%) | - | 194 (39%) | - | 288 (58%) | - |
| 2. Aggregator early stop | 40 (8%) | - | 248 (50%) | 117 (23%) | - | 134 (27%) | - |
| 3. Confidence debate | 0 | - | - | 265 (53%) | 14 (3%) | 220 (44%) | 0.73 |
| 4. Gated confidence debate | 15 (3%) | 15 (3%) | - | 254 (51%) | 12 (2%) | 218 (44%) | 0.73 |

- **Gate passed**: methods 1 and 4 found all agents agreeing after round 1 and stopped there (n + 1 calls). Otherwise method 1 ran the original MADAM-RAG rounds 2-3 and method 4 the confidence rounds.
- **Aggregator stop**: method 2's aggregator said `Stop Debate: yes`.
- **Baseline stop (bs)**: MADAM-RAG's own rule, no agent changed its answer since the previous round (method 3: `unknown` counts as an answer).
- **Agent exits**: method 3 / 4 agents that answered `unknown` and left the debate.

## triviaqa

499 questions, the same for every method. Left out because the API refused them for at least one method: `dpql_2831`.

| Method | Acc | F1 | EM | Format ok | Rounds | LLM calls | Input tok | Output tok | Total tok | Tokens vs MADAM-RAG | Cost (USD, all) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MADAM-RAG (reference) | 73.3% | 0.789 | 81.8% | 100% | 2.67 | 15.2 | 8,406 | 1,573 | 9,980 | - | 0.2988 |
| 1. Agreement gate | 72.3% | 0.785 | 81.8% | 100% | 2.08 | 12.1 | 6,526 | 1,247 | 7,773 | -22% | 0.2327 |
| 2. Aggregator early stop | 67.9% | 0.776 | 83.6% | 100% | 1.47 | 8.8 | 4,204 | 862 | 5,066 | -49% | 0.1517 |
| 3. Confidence debate | 74.5% | 0.789 | 81.4% | 100% | 2.65 | 13.9 | 7,459 | 1,122 | 8,581 | -14% | 0.2569 |
| 4. Gated confidence debate | 72.1% | 0.786 | 82.2% | 100% | 2.06 | 11.6 | 6,147 | 988 | 7,135 | -29% | 0.2136 |

Tokens and calls are means per question. Cost is the total over all questions.

### How each run stopped

| Method | Stopped after round 1 | Gate passed | Aggregator stop | Baseline stop (bs) | All agents unknown | Reached max rounds | Agent exits / question |
|---|---:|---:|---:|---:|---:|---:|---:|
| MADAM-RAG (reference) | 0 | - | - | 413 (83%) | - | 86 (17%) | - |
| 1. Agreement gate | 223 (45%) | 223 (45%) | - | 191 (38%) | - | 85 (17%) | - |
| 2. Aggregator early stop | 312 (63%) | - | 469 (94%) | 11 (2%) | - | 19 (4%) | - |
| 3. Confidence debate | 0 | - | - | 392 (79%) | 14 (3%) | 93 (19%) | 0.38 |
| 4. Gated confidence debate | 222 (44%) | 222 (44%) | - | 175 (35%) | 12 (2%) | 90 (18%) | 0.34 |

- **Gate passed**: methods 1 and 4 found all agents agreeing after round 1 and stopped there (n + 1 calls). Otherwise method 1 ran the original MADAM-RAG rounds 2-3 and method 4 the confidence rounds.
- **Aggregator stop**: method 2's aggregator said `Stop Debate: yes`.
- **Baseline stop (bs)**: MADAM-RAG's own rule, no agent changed its answer since the previous round (method 3: `unknown` counts as an answer).
- **Agent exits**: method 3 / 4 agents that answered `unknown` and left the debate.

