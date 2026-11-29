# MADAM-RAG variants: 100-question results (2026-11-22)

Model `Qwen/Qwen3-8B` (SiliconFlow), max 3 rounds, temperature 0, max 128 new tokens.
Source: `methods/gating-after-document-agent-lucas/results/Qwen3-8B-limit100/report.md`.
All methods ran on the same questions: RAMDocs 100; TriviaQA 98 (`bt_2646` and `qf_270` were refused by the API's content filter and left out).

Notes:
- Method 3 numbers here use the **old** leave rule, in which an agent could also leave because "another agent is better supported". It has since been changed to "your own document only".
- Method 4 (gated confidence debate) was added after this run, so it has no 100-question numbers. The 500-question run, in progress, covers all four methods plus MADAM-RAG.

## Combined table

| Method | RAMDocs Acc | RAMDocs Tokens | RAMDocs Δ Tokens | TriviaQA Acc | TriviaQA Tokens | TriviaQA Δ Tokens |
|---|---:|---:|---:|---:|---:|---:|
| MADAM-RAG (reference) | **48.0%** | 7,499 | - | 80.6% | 9,572 | - |
| 1. Agreement gate | 47.0% | 7,314 | −2% | 79.6% | 7,461 | −22% |
| 2. Aggregator early stop | 43.0% | **5,454** | **−27%** | 74.5% | **4,522** | **−53%** |
| 3. Confidence debate (old rule) | 44.0% | 5,919 | −21% | **82.7%** | 8,453 | −12% |

Tokens are means per question; Δ Tokens is the change from MADAM-RAG.

<details><summary>Full table (F1, EM, misinformation, rounds, calls)</summary>

| Method | RAMDocs Acc | RAMDocs F1 | RAMDocs Misinfo ↓ | RAMDocs Rounds | RAMDocs Calls | RAMDocs Tokens | RAMDocs Tok vs MADAM | TriviaQA Acc | TriviaQA F1 | TriviaQA EM | TriviaQA Rounds | TriviaQA Calls | TriviaQA Tokens | TriviaQA Tok vs MADAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MADAM-RAG (reference) | **48.0%** | **0.640** | **19.0%** | 2.74 | 12.3 | 7,499 | - | 80.6% | 0.861 | 88.8% | 2.62 | 14.8 | 9,572 | - |
| 1. Agreement gate | 47.0% | 0.637 | **19.0%** | 2.56 | 11.8 | 7,314 | −2% | 79.6% | 0.857 | 88.8% | 2.03 | 11.8 | 7,461 | −22% |
| 2. Aggregator early stop | 43.0% | 0.618 | 20.0% | **1.98** | **9.3** | **5,454** | **−27%** | 74.5% | 0.846 | **90.8%** | **1.37** | **8.2** | **4,522** | **−53%** |
| 3. Confidence debate (old rule) | 44.0% | 0.572 | 23.0% | 2.70 | 10.2 | 5,919 | −21% | **82.7%** | **0.867** | 88.8% | 2.61 | 13.6 | 8,453 | −12% |

Rounds, calls and tokens are means per question.

</details>

## How each run stopped

| Method | RAMDocs: stop after R1 | RAMDocs: gate passed | RAMDocs: aggregator stop | RAMDocs: bs | RAMDocs: all unknown | RAMDocs: max rounds | TriviaQA: stop after R1 | TriviaQA: gate passed | TriviaQA: aggregator stop | TriviaQA: bs | TriviaQA: all unknown | TriviaQA: max rounds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MADAM-RAG (reference) | 0 | - | - | 64% | - | 36% | 0 | - | - | 89% | - | 11% |
| 1. Agreement gate | 14% | 14% | - | 51% | - | 35% | 47% | 47% | - | 42% | - | 11% |
| 2. Aggregator early stop | 25% | - | 74% | 18% | - | 8% | 69% | - | 97% | 1% | - | 2% |
| 3. Confidence debate (old rule) | 0 | - | - | 60% | 18% | 22% | 0 | - | - | 82% | 7% | 11% |

Agent exits per question for method 3: 1.26 on RAMDocs and 0.60 on TriviaQA.

## Takeaways

- **Agreement gate** is the safest saver. It costs about 1 point of accuracy on both datasets, saves 22% of tokens on TriviaQA (gate passes on 47%), and saves almost nothing on RAMDocs, where agents rarely agree in round 1 (14%).
- **Aggregator early stop** is the cheapest (−27% / −53% tokens) but loses 5–6 points of accuracy. The aggregator says stop too often (74% / 97%).
- **Confidence debate** gives the best TriviaQA accuracy (+2.1) but hurts RAMDocs (−4, misinfo +4) because agents with valid answers left the debate. The "own document only" fix targets exactly this; the 500 run will show whether it worked.
