# MADAM-RAG gating / early-stop results

Model `Qwen/Qwen3-8B`, max 3 rounds, temperature 0.0, max 128 new tokens. Folder `Qwen3-8B-limit500`, generated 2026-11-23 08:13.

## ramdocs

497 questions, the same for every method. Left out because the API refused them for at least one method: `ramdocs:0141`, `ramdocs:0282`, `ramdocs:0491`.

| Method | Acc | F1 | Misinfo ↓ | Format ok | Rounds | LLM calls | Input tok | Output tok | Total tok | Tokens vs MADAM-RAG | Cost (USD, all) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MADAM-RAG (reference) | 23.1% | 0.580 | 14.7% | 100% | 2.80 | 18.2 | 11,878 | 1,897 | 13,775 | - | 0.4108 |
| 1. Agreement gate | 22.7% | 0.579 | 14.1% | 100% | 2.76 | 18.0 | 11,865 | 1,879 | 13,744 | -0% | 0.4099 |
| 2. Aggregator early stop | 24.7% | 0.586 | 15.1% | 100% | 2.45 | 16.3 | 10,568 | 1,676 | 12,245 | -11% | 0.3651 |
| 3. Confidence debate | 26.6% | 0.624 | 19.7% | 100% | 2.81 | 16.2 | 9,455 | 1,198 | 10,653 | -23% | 0.3177 |
| 4. Gated confidence debate | 27.2% | 0.624 | 19.9% | 100% | 2.77 | 17.0 | 10,327 | 1,314 | 11,641 | -15% | 0.3471 |

Tokens and calls are means per question. Cost is the total over all questions.

### How each run stopped

| Method | Stopped after round 1 | Gate passed | Aggregator stop | Baseline stop (bs) | All agents unknown | Reached max rounds | Agent exits / question |
|---|---:|---:|---:|---:|---:|---:|---:|
| MADAM-RAG (reference) | 0 | - | - | 211 (42%) | - | 286 (58%) | - |
| 1. Agreement gate | 17 (3%) | 17 (3%) | - | 194 (39%) | - | 286 (58%) | - |
| 2. Aggregator early stop | 40 (8%) | - | 247 (50%) | 117 (24%) | - | 133 (27%) | - |
| 3. Confidence debate | 0 | - | - | 264 (53%) | 14 (3%) | 219 (44%) | 0.73 |
| 4. Gated confidence debate | 15 (3%) | 15 (3%) | - | 253 (51%) | 12 (2%) | 217 (44%) | 0.73 |

- **Gate passed**: methods 1 and 4 found all agents agreeing after round 1 and stopped there (n + 1 calls). Otherwise method 1 ran the original MADAM-RAG rounds 2-3 and method 4 the confidence rounds.
- **Aggregator stop**: method 2's aggregator said `Stop Debate: yes`.
- **Baseline stop (bs)**: MADAM-RAG's own rule, no agent changed its answer since the previous round (method 3: `unknown` counts as an answer).
- **Agent exits**: method 3 / 4 agents that answered `unknown` and left the debate.

## triviaqa

490 questions, the same for every method. Left out because the API refused them for at least one method: `bt_2646`, `dpql_2831`, `jp_1261`, `qb_4016`, `qf_270`, `qw_14134`, `sfq_12465`, `sfq_7997`, `sfq_8496`, `sfq_8824`.

| Method | Acc | F1 | EM | Format ok | Rounds | LLM calls | Input tok | Output tok | Total tok | Tokens vs MADAM-RAG | Cost (USD, all) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MADAM-RAG (reference) | 73.5% | 0.788 | 81.6% | 100% | 2.67 | 15.2 | 8,387 | 1,570 | 9,957 | - | 0.2927 |
| 1. Agreement gate | 72.4% | 0.785 | 81.6% | 100% | 2.07 | 12.0 | 6,492 | 1,241 | 7,733 | -22% | 0.2273 |
| 2. Aggregator early stop | 68.0% | 0.776 | 83.5% | 100% | 1.47 | 8.8 | 4,196 | 861 | 5,056 | -49% | 0.1487 |
| 3. Confidence debate | 74.7% | 0.789 | 81.2% | 100% | 2.64 | 13.9 | 7,450 | 1,121 | 8,571 | -14% | 0.2520 |
| 4. Gated confidence debate | 72.2% | 0.786 | 82.0% | 100% | 2.06 | 11.6 | 6,119 | 985 | 7,105 | -29% | 0.2089 |

Tokens and calls are means per question. Cost is the total over all questions.

### How each run stopped

| Method | Stopped after round 1 | Gate passed | Aggregator stop | Baseline stop (bs) | All agents unknown | Reached max rounds | Agent exits / question |
|---|---:|---:|---:|---:|---:|---:|---:|
| MADAM-RAG (reference) | 0 | - | - | 405 (83%) | - | 85 (17%) | - |
| 1. Agreement gate | 221 (45%) | 221 (45%) | - | 185 (38%) | - | 84 (17%) | - |
| 2. Aggregator early stop | 307 (63%) | - | 460 (94%) | 11 (2%) | - | 19 (4%) | - |
| 3. Confidence debate | 0 | - | - | 384 (78%) | 14 (3%) | 92 (19%) | 0.38 |
| 4. Gated confidence debate | 220 (45%) | 220 (45%) | - | 169 (34%) | 12 (2%) | 89 (18%) | 0.34 |

- **Gate passed**: methods 1 and 4 found all agents agreeing after round 1 and stopped there (n + 1 calls). Otherwise method 1 ran the original MADAM-RAG rounds 2-3 and method 4 the confidence rounds.
- **Aggregator stop**: method 2's aggregator said `Stop Debate: yes`.
- **Baseline stop (bs)**: MADAM-RAG's own rule, no agent changed its answer since the previous round (method 3: `unknown` counts as an answer).
- **Agent exits**: method 3 / 4 agents that answered `unknown` and left the debate.

