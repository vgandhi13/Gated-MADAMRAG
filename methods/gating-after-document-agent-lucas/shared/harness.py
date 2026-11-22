"""Run one strategy on one dataset: resumable checkpointing, scoring, metrics.

Output: <output_dir>/<dataset>/<method>/{manifest.json, predictions.jsonl, metrics.json}
Rerunning the same command resumes from predictions.jsonl.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from baselines.data import DATASETS, load_examples, sha256
from baselines.run import read_checkpoint, write_json
from baselines.scoring import parse_answers, score_answers, summarize
from shared.llm import API_URL


def make_config(args, strategy, dataset, path):
    return {'dataset': dataset, 'method': strategy.NAME, 'kind': strategy.KIND,
            'signal': strategy.SIGNAL, 'api_url': API_URL, 'model': args.model,
            'input_sha256': sha256(path), 'max_rounds': args.max_rounds,
            'max_new_tokens': args.max_new_tokens, 'temperature': args.temperature,
            'enable_thinking': args.enable_thinking,
            'thinking_budget': args.thinking_budget if args.enable_thinking else None,
            'seed': args.seed, 'limit': args.limit,
            'price_usd_per_million_tokens': {'input': args.input_price, 'output': args.output_price}}


def evaluate(args, strategy, llm, dataset):
    path = Path(DATASETS[dataset]).resolve()
    examples = load_examples(dataset, path)[:args.limit]
    run_dir = args.output_dir / dataset / strategy.NAME
    run_dir.mkdir(parents=True, exist_ok=True)
    config = make_config(args, strategy, dataset, path)
    manifest_path = run_dir / 'manifest.json'
    manifest = {'config': config, 'sessions': []}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['config'] != config:
            raise ValueError(f'Configuration changed: {manifest_path}; use a new --output-dir')
    session = {'started_at': datetime.now(timezone.utc).isoformat(), 'workers': args.workers,
               'max_concurrency': args.max_concurrency}
    manifest['sessions'].append(session)
    write_json(manifest_path, manifest)
    results_path = run_dir / 'predictions.jsonl'
    rows = read_checkpoint(results_path)
    if any(r['stop_reason'] == 'api_error' for r in rows):    # retry those questions on resume
        rows = [r for r in rows if r['stop_reason'] != 'api_error']
        results_path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    done = {r['id'] for r in rows}
    remaining = [e for e in examples if e['id'] not in done]
    print(f'[{strategy.NAME}] {dataset}: {len(rows)} saved, {len(remaining)} remaining', flush=True)
    begin = time.monotonic()

    def run_one(example):
        start = time.monotonic()
        try:
            result = strategy.run(example, llm, args)
        except RuntimeError as exc:   # e.g. provider content filter (HTTP 451): score as no answer
            print(f'{example["id"]}: skipped after API error: {str(exc)[:200]}', flush=True)
            result = {'prediction': 'All Correct Answers: []. Explanation: API error.', 'calls': [],
                      'debate': [], 'rounds': 0, 'stop_reason': 'api_error',
                      'signal': strategy.SIGNAL, 'stopped_before_max': False,
                      'error': str(exc)[:500]}
        return result, time.monotonic() - start

    with results_path.open('a') as output, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run_one, e): e for e in remaining}
        for future in as_completed(futures):
            e, (result, seconds) = futures[future], future.result()
            answers, valid = parse_answers(result['prediction'])
            calls = result['calls']
            input_tokens = sum(c['input_tokens'] for c in calls)
            output_tokens = sum(c['output_tokens'] for c in calls)
            row = {'id': e['id'], 'index': e['index'], 'question': e['question'],
                   'dataset': dataset, 'method': strategy.NAME,
                   'document_count': len(e['documents']),
                   'gold_answers': e['gold_answers'], 'wrong_answers': e['wrong_answers'],
                   **result, 'predicted_answers': answers,
                   'scores': score_answers(answers, e, dataset, valid),
                   'input_tokens': input_tokens, 'output_tokens': output_tokens,
                   'total_tokens': input_tokens + output_tokens,
                   'reasoning_tokens': sum(c['reasoning_tokens'] for c in calls),
                   'llm_calls': len(calls), 'cost_usd': sum(c['cost_usd'] for c in calls),
                   'query_seconds': seconds}
            output.write(json.dumps(row, ensure_ascii=False) + '\n')
            output.flush()
            rows.append(row)
            print(f'[{strategy.NAME}] {dataset}: {len(rows)}/{len(examples)} ({e["id"]}, '
                  f'{row["rounds"]} rounds, {row["llm_calls"]} calls, {row["stop_reason"]}, '
                  f'{seconds:.1f}s, ${row["cost_usd"]:.5f})', flush=True)
    session.update(finished_at=datetime.now(timezone.utc).isoformat(),
                   wall_seconds=time.monotonic() - begin, queries=len(remaining))
    write_json(manifest_path, manifest)
    return write_metrics(run_dir, rows, manifest)


def write_metrics(run_dir, rows, manifest):
    n = len(rows)
    metrics = summarize(rows)
    metrics.update(
        stop_round1_rate=sum(r['rounds'] == 1 for r in rows) / n,
        stopped_before_max_rate=sum(r['stopped_before_max'] for r in rows) / n,
        stop_reasons=dict(Counter(r['stop_reason'] for r in rows)),
        rounds_histogram={str(k): v for k, v in sorted(Counter(r['rounds'] for r in rows).items())},
        mean_reasoning_tokens=sum(r['reasoning_tokens'] for r in rows) / n,
        total_cost_usd=sum(r['cost_usd'] for r in rows),
        mean_cost_usd=sum(r['cost_usd'] for r in rows) / n,
        mean_query_seconds=sum(r['query_seconds'] for r in rows) / n,
        wall_seconds=sum(s.get('wall_seconds', 0) for s in manifest['sessions']))
    write_json(run_dir / 'metrics.json', metrics)
    return metrics
