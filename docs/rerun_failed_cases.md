# Task: rerun the failed cases of the 500-question run and update the final results

For an AI agent working in a clone of this repository, on branch `token-efficient-madamrag-lucas`.
Run every command from the repository root.

## Background

`methods/gating-after-document-agent-lucas/results/Qwen3-8B-limit500/` holds the 500-question
comparison on RAMDocs and TriviaQA (top-5 passages). Five methods ran on Qwen/Qwen3-8B through the
SiliconFlow API: `madam_rag` (reference), `agreement_gate`, `aggregator_early_stop`,
`confidence_debate` and `gated_confidence_debate`. Each `<dataset>/<method>/` folder has
`manifest.json`, `predictions.jsonl` and `metrics.json`.

A few questions failed because SiliconFlow's content filter refused a prompt with
**HTTP 451** ("It appears to contain prohibited or sensitive content"). These were not code errors.
A failed question is saved with `"stop_reason": "api_error"` and an empty answer. The report and
the results page leave a question out for **every** method if **any** method failed on it, so
each failure removes a question from the comparison.

The list of failures is `results/Qwen3-8B-limit500/failed_cases.csv`
(columns: `dataset, method, id, index, failed_stage, http_status, question, error`).
Regenerate it at any time with:

```bash
python3 docs/list_failed_cases.py
```

## Rules

1. **Do not change the run configuration.** `manifest.json` stores the model, API URL, max rounds (3),
   max new tokens (128), temperature (0), thinking off and seed (42). The runner refuses to resume if
   any of them differ (`ValueError: Configuration changed`). Do not edit a manifest to get past this.
2. **Use the same backend: Qwen/Qwen3-8B on SiliconFlow** (`https://api.siliconflow.com/v1`).
   Results from another provider or a local model are not comparable: the same model on a different
   backend gives different outputs (local vLLM MADAM-RAG scored 26.8% on RAMDocs, the API run 23.4%).
   If a question still fails after the retries below, leave it as `api_error`. Do not fill it in from
   another backend.
3. **Do not edit `predictions.jsonl` by hand.** The runner rewrites it on resume.
4. Never print or commit the API key.

## Status (2026-11-29)

One rerun on SiliconFlow already passed 15 of the 17 failures. Two are still refused:
`ramdocs:0141` (agreement_gate) and TriviaQA `dpql_2831` (gated_confidence_debate). Both datasets
compare on 499 questions. Retrying these two is the remaining work.

## Steps

### 1. Set up

```bash
git pull
python3 --version                      # 3.10+; the runner uses only the standard library
echo 'SILICONFLOW_API_KEY=...' > .env  # or export SILICONFLOW_API_KEY; .env is gitignored
python3 docs/list_failed_cases.py      # see what is still failed before you start
```

If the list is empty and every method has 500 questions, skip to step 3.

### 2. Rerun only the failed questions

```bash
bash scripts/run_method_comparison.sh 500
```

This command resumes. For each dataset and method, the runner drops the saved `api_error` rows and
runs only those questions again. Questions that already succeeded are skipped (log line:
`[<method>] <dataset>: 499 saved, 1 remaining`). A full pass over the remaining failures takes about
5–15 minutes. Rate limits (HTTP 429) are retried automatically. If you see many 429s, lower the
load with `WORKERS=2 MAX_CONCURRENCY=4 bash scripts/run_method_comparison.sh 500`.

To retry one method or dataset only:

```bash
bash scripts/run_method_comparison.sh 500 --methods confidence_debate --datasets triviaqa
```

Then check:

```bash
python3 docs/list_failed_cases.py --check
```

The filter decision is not fully deterministic, so some refused questions pass on a retry.
**Run step 2 up to 3 times in total.** Stop early once `--check` reports 0. After 3 passes, accept
what remains: those questions stay excluded.

### 3. Rebuild the report, the CSV and the results page

```bash
python3 methods/gating-after-document-agent-lucas/run_benchmark.py --limit 500 --summary-only
python3 docs/list_failed_cases.py
python3 docs/build_methods_results.py
```

- `--summary-only` rewrites `results/Qwen3-8B-limit500/report.md` from the saved predictions
  (if the flag fails, `run_method_comparison.sh 500` with nothing left to run also rewrites it).
- `build_methods_results.py` recomputes every number on `docs/methods_results.html` from the
  prediction files (via `docs/results_stats.py`), including the question counts.

### 4. Check the results and update the text

Print the key numbers:

```bash
python3 docs/results_stats.py | grep -E '^(ram|tqa)\.(n|dropped)|\.(acc|dtok)$'
```

The page text is in `docs/methods_results.template.html`; numbers in `{{...}}` update by themselves.
Update by hand only what the numbers can change:

- **Ranking.** The method sections are ordered by mean accuracy over the two datasets
  (it was: confidence debate > gated confidence debate > MADAM-RAG API > agreement gate >
  aggregator early stop). If the order changes, reorder the sections and their "Rank N" labels and
  the table of contents. Also change which method is highlighted as best: the `conf` key in the
  `CLS` map and the `best` row class in the page script.
- **The note "Why fewer than 500 questions"** in the Results section. Make it say what happened:
  how many questions were rerun, how many passed, and how many are still excluded per dataset.
  If none are excluded, replace the paragraph with one sentence saying all 500 questions are included.
- **The analysis bullets.** They use `{{...}}` numbers, but check that the words still fit them,
  for example "small gain" or "fewer extra answers".

Rebuild after editing: `python3 docs/build_methods_results.py`.

### 5. Commit

```bash
git add methods/gating-after-document-agent-lucas/results/Qwen3-8B-limit500 docs/methods_results.html docs/methods_results.template.html
git commit -m "Rerun API-refused cases of the 500-question run; update results"
git push
```

## What to report back

- For each (dataset, method): how many failed before, how many passed on rerun, and how many remain.
- The final question counts used for the comparison (RAMDocs n, TriviaQA n).
- The new accuracy and token change for each method, and whether the ranking changed.
- Any error other than HTTP 451 or 429, with its message.

The results page is published at https://claude.ai/artifact/FPpVnXCNSAAe1KjQpiM61t. The person who
owns it republishes it from the rebuilt `docs/methods_results.html`.
