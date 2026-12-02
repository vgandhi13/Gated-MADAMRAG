"""Offline evaluation of the pre-debate conflict router (CPU only).

For threshold tau, each query is answered by the saved MADAM-RAG prediction when
p_conflict >= tau and by the saved Standard RAG prediction otherwise. Both baselines
use greedy decoding with fixed prompts, so this equals running the routed pipeline.
Cost per query = detector tokens + tokens of the chosen branch.
"""
import argparse
import csv
import json
from pathlib import Path

from baselines.data import load_examples
from baselines.run import write_json

METRICS = ['accuracy', 'precision', 'recall', 'f1']


def load_rows(path, key='id'):
    return {r[key]: r for r in map(json.loads, Path(path).read_text().splitlines())}


def auroc(scores, labels):
    """Mann-Whitney AUROC with tied scores counted as 1/2. None if one class is empty."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def route(detections, srag, madam, tau):
    """Return per-query composed rows for one threshold."""
    rows = []
    for qid, det in detections.items():
        p = det['p_conflict']
        debate = p is not None and p >= tau
        chosen = madam[qid] if debate else srag[qid]
        rows.append({'id': qid, 'debate': debate, 'scores': chosen['scores'],
                     'total_tokens': det['total_tokens'] + chosen['total_tokens'],
                     'detector_tokens': det['total_tokens']})
    return rows


def metrics(rows, madam_cost, srag, madam):
    n = len(rows)
    result = {m: 100 * sum(r['scores'][m] for r in rows) / n for m in METRICS}
    rate = sum(r['debate'] for r in rows) / n
    result.update({
        'debate_rate': 100 * rate,
        'mean_total_tokens': sum(r['total_tokens'] for r in rows) / n,
        'mean_detector_tokens': sum(r['detector_tokens'] for r in rows) / n,
    })
    result['relative_cost'] = 100 * result['mean_total_tokens'] / madam_cost
    # Expected accuracy of routing the same share of queries to debate at random.
    acc = lambda d: 100 * sum(r['scores']['accuracy'] for r in d.values()) / len(d)
    result['random_routing_accuracy'] = (1 - rate) * acc(srag) + rate * acc(madam)
    return result


def labels_for(dataset, examples, srag, madam, input_path):
    labels = {'debate_helps': {e['id']: bool(madam[e['id']]['scores']['accuracy'] >
                                             srag[e['id']]['scores']['accuracy'])
                               for e in examples}}
    if dataset == 'ramdocs':
        raw = [json.loads(l) for l in Path(input_path).read_text().splitlines() if l.strip()]
        types = {e['id']: {d.get('type') for d in raw[e['index']]['documents']} for e in examples}
        labels['has_misinfo'] = {k: 'misinfo' in v for k, v in types.items()}
        labels['has_noise_or_misinfo'] = {k: bool(v & {'misinfo', 'noise'}) for k, v in types.items()}
        labels['multiple_gold_answers'] = {e['id']: len(e['gold_answers']) > 1 for e in examples}
    return labels


def evaluate_detector(dataset, examples, input_path, det_path, srag, madam, taus):
    detections = load_rows(det_path)
    ids = {e['id'] for e in examples}
    if set(detections) != ids or set(srag) != ids or set(madam) != ids:
        raise ValueError(f'ID mismatch between detections, baselines, and {dataset} data')
    madam_cost = sum(r['total_tokens'] for r in madam.values()) / len(madam)
    sweep = [{'tau': tau, **metrics(route(detections, srag, madam, tau), madam_cost, srag, madam)}
             for tau in taus]
    order = [e['id'] for e in examples]
    scores = [detections[i]['p_conflict'] if detections[i]['p_conflict'] is not None else 0.0
              for i in order]
    aurocs = {name: auroc(scores, [lab[i] for i in order])
              for name, lab in labels_for(dataset, examples, srag, madam, input_path).items()}
    return sweep, aurocs, sum(d['p_conflict'] is None for d in detections.values())


def reference_rows(srag, madam):
    madam_cost = sum(r['total_tokens'] for r in madam.values()) / len(madam)
    zero = {'p_conflict': 0.0, 'total_tokens': 0}
    one = {'p_conflict': 1.0, 'total_tokens': 0}
    oracle = {i: {'p_conflict': float(madam[i]['scores']['accuracy'] > srag[i]['scores']['accuracy']),
                  'total_tokens': 0} for i in srag}
    return {name: metrics(route(dets, srag, madam, 0.5), madam_cost, srag, madam)
            for name, dets in [('standard_rag', {i: zero for i in srag}),
                               ('madam_rag', {i: one for i in srag}),
                               ('oracle_router', oracle)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detections-root', type=Path, required=True,
                        help='Directory with <dataset>/<detector>/detections.jsonl')
    parser.add_argument('--baseline-root', action='append', required=True,
                        metavar='DATASET=DIR', help='e.g. ramdocs=/work/.../ramdocs-...-20261028')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--tau', type=float, default=0.5)
    args = parser.parse_args()
    out = args.output_dir or args.detections_root / 'composed'
    taus = [args.tau]
    lines = []
    summary = []
    for spec in args.baseline_root:
        dataset, root = spec.split('=', 1)
        root = Path(root) / dataset
        srag = load_rows(root / 'standard_rag/predictions.jsonl')
        madam = load_rows(root / 'madam_rag/predictions.jsonl')
        input_path = json.loads((root / 'madam_rag/manifest.json').read_text())['config']['input_path']
        examples = [e for e in load_examples(dataset, input_path) if e['id'] in srag]
        refs = reference_rows(srag, madam)
        lines += [f'\n## {dataset}\n', '| System | tau | Acc | F1 | Debate % | Tokens | Cost % | '
                  'Random-routing Acc | AUROC debate_helps | AUROC conflict |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name, m in refs.items():
            lines.append(f"| {name} | | {m['accuracy']:.1f} | {m['f1']:.1f} | {m['debate_rate']:.1f} | "
                         f"{m['mean_total_tokens']:.0f} | {m['relative_cost']:.1f} | | | |")
            summary.append({'dataset': dataset, 'system': name, **m})
        for det_path in sorted((args.detections_root / dataset).glob('*/detections.jsonl')):
            name = det_path.parent.name
            sweep, aurocs, unparsed = evaluate_detector(dataset, examples, input_path, det_path,
                                                       srag, madam, taus)
            target = out / dataset / name
            target.mkdir(parents=True, exist_ok=True)
            with (target / 'sweep.csv').open('w') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(sweep[0]))
                writer.writeheader()
                writer.writerows(sweep)
            write_json(target / 'auroc.json', {**aurocs, 'unparsed_detections': unparsed})
            conflict = aurocs.get('has_misinfo')
            fmt = lambda v: f'{v:.3f}' if v is not None else '–'
            for row in sweep:
                lines.append(f"| {name} | {row['tau']} | {row['accuracy']:.1f} | {row['f1']:.1f} | "
                             f"{row['debate_rate']:.1f} | {row['mean_total_tokens']:.0f} | "
                             f"{row['relative_cost']:.1f} | {row['random_routing_accuracy']:.1f} | "
                             f"{fmt(aurocs['debate_helps'])} | {fmt(conflict)} |")
                summary.append({'dataset': dataset, 'system': name, **row, **aurocs})
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'summary.json', summary)
    report = ('# Pre-debate conflict router (offline composition)\n\nCost % is relative to '
              'MADAM-RAG. Random-routing Acc is the expected accuracy of sending the same share '
              'of queries to debate at random. AUROC conflict uses RAMDocs misinfo labels '
              '(evaluation only).\n' + '\n'.join(lines) + '\n')
    (out / 'summary.md').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
