"""Markdown report over a results folder: <output_dir>/<dataset>/<method>/predictions.jsonl.

Every method is scored on the questions that ALL methods of that dataset have finished, so the
numbers compare the same cases even if a run is still incomplete.
"""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

from baselines.scoring import summarize

ORDER = ['madam_rag', 'agreement_gate', 'aggregator_early_stop', 'confidence_debate', 'gated_confidence_debate']
LABEL = {'madam_rag': 'MADAM-RAG (reference)', 'agreement_gate': '1. Agreement gate',
         'aggregator_early_stop': '2. Aggregator early stop', 'confidence_debate': '3. Confidence debate',
         'gated_confidence_debate': '4. Gated confidence debate'}
GATED = ('agreement_gate', 'gated_confidence_debate')
DROPOUT = ('confidence_debate', 'gated_confidence_debate')
# stop_reason -> report column
STOPS = {'gate_pass': 'gate', 'aggregator_stop': 'aggregator', 'stable_agent_answers': 'bs',
         'answers_unchanged': 'bs', 'all_unknown': 'unknown', 'max_rounds': 'max', 'api_error': 'error'}


def _rows(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _pct(k, n):
    return f'{k} ({k / n:.0%})' if k else '0'


def dataset_section(dataset_dir):
    runs = {p.parent.name: _rows(p) for p in dataset_dir.glob('*/predictions.jsonl')}
    runs = {m: r for m, r in runs.items() if r}
    if not runs:
        return []
    names = sorted(runs, key=lambda m: ORDER.index(m) if m in ORDER else 99)
    common = set.intersection(*({r['id'] for r in rows} for rows in runs.values()))
    # A question the API refused for any method (e.g. content filter, HTTP 451) is left out for all.
    failed = {r['id']: r.get('error', '')[:120] for rows in runs.values() for r in rows
              if r['id'] in common and r['stop_reason'] == 'api_error'}
    common -= set(failed)
    runs = {m: [r for r in rows if r['id'] in common] for m, rows in runs.items()}
    n = len(common)
    trivia = dataset_dir.name == 'triviaqa'
    out = [f'## {dataset_dir.name}', '', f'{n} questions, the same for every method.'
           + (f' Left out because the API refused them for at least one method: '
              + ', '.join(f'`{i}`' for i in sorted(failed)) + '.' if failed else ''), '']
    if not n:
        return out
    metrics = {m: summarize(runs[m]) for m in names}
    ref = metrics.get('madam_rag')

    extra = ('EM', 'triviaqa_em') if trivia else ('Misinfo ↓', 'misinformation')
    out += ['| Method | Acc | F1 | ' + extra[0] + ' | Format ok | Rounds | LLM calls | Input tok | '
            'Output tok | Total tok | Tokens vs MADAM-RAG | Cost (USD, all) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in names:
        x = metrics[m]
        vs = f'{x["mean_total_tokens"] / ref["mean_total_tokens"] - 1:+.0%}' if ref and m != 'madam_rag' else '-'
        cost = sum(r['cost_usd'] for r in runs[m])
        val = x.get(extra[1])
        out.append(f'| {LABEL.get(m, m)} | {x["accuracy"]:.1%} | {x["f1"]:.3f} | '
                   f'{"-" if val is None else f"{val:.1%}"} | {x["format_valid"]:.0%} | '
                   f'{x["mean_rounds"]:.2f} | {x["mean_llm_calls"]:.1f} | {x["mean_input_tokens"]:,.0f} | '
                   f'{x["mean_output_tokens"]:,.0f} | {x["mean_total_tokens"]:,.0f} | {vs} | {cost:.4f} |')
    out += ['', 'Tokens and calls are means per question. Cost is the total over all questions.', '']

    out += ['### How each run stopped', '',
            '| Method | Stopped after round 1 | Gate passed | Aggregator stop | Baseline stop (bs) | '
            'All agents unknown | Reached max rounds | Agent exits / question |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in names:
        rows = runs[m]
        c = Counter(STOPS.get(r['stop_reason'], r['stop_reason']) for r in rows)
        r1 = sum(r['rounds'] == 1 for r in rows)
        exits = (f'{sum(len(d.get("exited", [])) for r in rows for d in r["debate"]) / n:.2f}'
                 if m in DROPOUT else '-')
        cell = lambda k, applies: _pct(c[k], n) if applies else '-'
        out.append(f'| {LABEL.get(m, m)} | {_pct(r1, n)} | {cell("gate", m in GATED)} | '
                   f'{cell("aggregator", m == "aggregator_early_stop")} | {cell("bs", True)} | '
                   f'{cell("unknown", m in DROPOUT)} | {_pct(c["max"], n)} | {exits} |')
    out += ['', '- **Gate passed**: methods 1 and 4 found all agents agreeing after round 1 and stopped '
            'there (n + 1 calls). Otherwise method 1 ran the original MADAM-RAG rounds 2-3 and method 4 '
            'the confidence rounds.',
            '- **Aggregator stop**: method 2\'s aggregator said `Stop Debate: yes`.',
            '- **Baseline stop (bs)**: MADAM-RAG\'s own rule, no agent changed its answer since the previous '
            'round (method 3: `unknown` counts as an answer).',
            '- **Agent exits**: method 3 / 4 agents that answered `unknown` and left the debate.', '']
    return out


def summary_markdown(output_dir):
    output_dir = Path(output_dir)
    config = next(output_dir.glob('*/*/manifest.json'), None)
    cfg = json.loads(config.read_text())['config'] if config else {}
    out = ['# MADAM-RAG gating / early-stop results', '',
           f'Model `{cfg.get("model", "?")}`, max {cfg.get("max_rounds", "?")} rounds, '
           f'temperature {cfg.get("temperature", "?")}, max {cfg.get("max_new_tokens", "?")} new tokens. '
           f'Folder `{output_dir.name}`, generated {datetime.now():%Y-%m-%d %H:%M}.', '']
    for dataset_dir in sorted(p for p in output_dir.iterdir() if p.is_dir() and p.name != 'logs'):
        out += dataset_section(dataset_dir)
    return '\n'.join(out)
