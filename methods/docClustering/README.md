# Running clustered MADAM-RAG

## Steps

1. **Update the environment.** Run `scripts/setup_baselines.sbatch` to install `gensim`, the library that loads the Word2Vec
   word vectors.
2. **Get the word vectors.** Download
   `GoogleNews-vectors-negative300.bin`, then set its path:
   ```bash
   export CLUSTER_WORD2VEC_PATH=/path/to/GoogleNews-vectors-negative300.bin
   ```
3. **Run the method.**
   ```bash
   sbatch scripts/run_baselines.sbatch \
     --baselines clustered_madam_rag \
     --similarity-threshold <tau> \
     --output-dir "$GATED_WORK/results/qwen3-8b"
   ```
   Use a new output directory whenever the threshold, max clusters or word-vector path
   changes.
4. **Run `madam_rag`** into the same output directory, from this branch. Costs are
   reported relative to it.
5. **Summarize.** Run `scripts/summarize_baselines.sbatch`. The table includes a
   "Mean agents" column.

## Appendix: CLI flags

| Flag | Meaning |
|---|---|
| `--baselines clustered_madam_rag` | Select this method. |
| `--similarity-threshold` | Required. Number from -1 to 1. Clusters stop merging when the best pair's average cosine similarity falls below it. Higher gives more, smaller clusters. |
| `--max-clusters` | Optional cap on clusters per query. Default: no cap. |
| `--word2vec-path` | Word-vector file. Default: `$CLUSTER_WORD2VEC_PATH`. |
