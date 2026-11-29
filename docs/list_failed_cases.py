#!/usr/bin/env python3
"""List the questions a method lost to an API error in the 500-question run, and write them to CSV.

    python3 docs/list_failed_cases.py            # writes results/Qwen3-8B-limit500/failed_cases.csv
    python3 docs/list_failed_cases.py --check    # exit 1 if any api_error row remains

Reads the latest row per question id in every predictions.jsonl.
"""
import csv
import json
import sys
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / 'methods/gating-after-document-agent-lucas/results/Qwen3-8B-limit500'
METHODS = ['madam_rag', 'agreement_gate', 'aggregator_early_stop', 'confidence_debate', 'gated_confidence_debate']
FIELDS = ['dataset', 'method', 'id', 'index', 'failed_stage', 'http_status', 'question', 'error']


def failed():
    out, counts = [], {}
    for ds in ['ramdocs', 'triviaqa']:
        for m in METHODS:
            rows = {}
            for line in open(RES / ds / m / 'predictions.jsonl'):
                d = json.loads(line)
                rows[d['id']] = d
            counts[(ds, m)] = len(rows)
            for i, d in rows.items():
                if d['stop_reason'] == 'api_error':
                    err = d.get('error', '')
                    out.append({'dataset': ds, 'method': m, 'id': i, 'index': d['index'],
                                'failed_stage': err.split(':')[0],
                                'http_status': next((c for c in ('451', '429', '500', '502', '503') if f'HTTP Error {c}' in err), ''),
                                'question': d['question'], 'error': err[:300]})
    out.sort(key=lambda r: (r['dataset'], r['index'], r['method']))
    return out, counts


def main():
    out, counts = failed()
    for (ds, m), n in counts.items():
        if n != 500:
            print(f'WARNING: {ds}/{m} has {n} questions, expected 500')
    if '--check' in sys.argv:
        print(f'{len(out)} api_error rows remain')
        sys.exit(1 if out else 0)
    with open(RES / 'failed_cases.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    print(f'{len(out)} failed (dataset, method, question) rows -> {RES / "failed_cases.csv"}')
    for r in out:
        print(f"  {r['dataset']:9s} {r['method']:24s} {r['id']:14s} {r['failed_stage']} HTTP {r['http_status']}")


if __name__ == '__main__':
    main()
