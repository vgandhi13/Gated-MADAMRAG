"""Run a pre-debate conflict detector over a dataset; resumable, one row per query.

Routing itself is evaluated offline by router/compose.py from these detections and
the saved Standard RAG / MADAM-RAG predictions.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import time

from baselines.data import DATASETS, ROOT, load_examples, sha256
from baselines.run import read_checkpoint, write_json

DETECTORS = ['yesno', 'reason', 'clef']


def code_hash():
    h = hashlib.sha256()
    for path in [ROOT / 'router/detectors.py', ROOT / 'router/run_detector.py',
                 ROOT / 'baselines/data.py']:
        h.update(str(path.relative_to(ROOT)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def evaluate(args):
    from router.detectors import ClefDetector, LLMDetector
    detector = None
    model_dir = Path(args.model).resolve()
    name = args.name or f'{model_dir.name}-{args.detector}'
    for dataset in args.datasets:
        path = Path(DATASETS[dataset]).resolve()
        examples = load_examples(dataset, path)[:args.limit]
        run_dir = args.output_dir / dataset / name
        run_dir.mkdir(parents=True, exist_ok=True)
        config = {
            'schema_version': 1, 'dataset': dataset, 'detector': args.detector,
            'question': args.question,
            'input_path': str(path), 'input_sha256': sha256(path), 'model': str(model_dir),
            'model_config_sha256': sha256(model_dir / 'config.json'),
            'code_sha256': code_hash(), 'seed': args.seed,
            'max_new_tokens': args.max_new_tokens if args.detector == 'reason' else
            (1 if args.detector == 'yesno' else 0),
            'max_model_len': args.max_model_len, 'enable_thinking': False,
            'limit': args.limit, 'expected_examples': len(examples),
        }
        manifest_path = run_dir / 'manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest['config'] != config:
                raise ValueError(f'Configuration changed: {manifest_path}; use a new output dir')
        else:
            import importlib.metadata
            packages = {}
            for p in ['vllm', 'torch', 'transformers']:
                try:
                    packages[p] = importlib.metadata.version(p)
                except importlib.metadata.PackageNotFoundError:
                    pass
            manifest = {'config': config, 'created_at': datetime.now(timezone.utc).isoformat(),
                        'python': platform.python_version(), 'packages': packages, 'jobs': []}
        manifest['jobs'].append(os.environ.get('SLURM_JOB_ID'))
        write_json(manifest_path, manifest)
        results_path = run_dir / 'detections.jsonl'
        rows = read_checkpoint(results_path)
        done = {r['id'] for r in rows}
        if len(done) != len(rows) or not done <= {e['id'] for e in examples}:
            raise ValueError(f'Unexpected or duplicate saved IDs in {results_path}')
        remaining = [e for e in examples if e['id'] not in done]
        print(f'{dataset}/{name}: {len(rows)} saved, {len(remaining)} remaining', flush=True)
        if remaining and detector is None:
            detector = (ClefDetector if args.detector == 'clef' else LLMDetector)(args)
        with results_path.open('a', buffering=1) as output:
            for start in range(0, len(remaining), args.batch_size):
                batch = remaining[start:start + args.batch_size]
                begin = time.monotonic()
                for e, result in zip(batch, detector.detect(batch)):
                    row = {'id': e['id'], 'index': e['index'], 'dataset': dataset,
                           'detector': name, 'document_count': len(e['documents']), **result,
                           'total_tokens': result['input_tokens'] + result['output_tokens']}
                    output.write(json.dumps(row, ensure_ascii=False) + '\n')
                    rows.append(row)
                output.flush()
                os.fsync(output.fileno())
                print(f'{dataset}/{name}: {len(rows)}/{len(examples)} '
                      f'({time.monotonic() - begin:.1f}s batch)', flush=True)
                write_json(run_dir / 'progress.json', {
                    'completed': len(rows), 'expected': len(examples),
                    'updated_at': datetime.now(timezone.utc).isoformat()})
        if {r['id'] for r in rows} != {e['id'] for e in examples}:
            raise ValueError(f'Incomplete run: {run_dir}')
        missing_p = sum(r['p_conflict'] is None for r in rows)
        print(json.dumps({'dataset': dataset, 'detector': name, 'examples': len(rows),
                          'unparsed': missing_p,
                          'mean_p_conflict': sum(r['p_conflict'] or 0 for r in rows) / len(rows),
                          'mean_total_tokens': sum(r['total_tokens'] for r in rows) / len(rows)}),
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detector', choices=DETECTORS, required=True)
    parser.add_argument('--model', default=os.environ.get('GATED_DETECTOR_MODEL'))
    parser.add_argument('--question', choices=['conflict', 'debate'], default='conflict',
                        help='Yes/No question asked of the detector')
    parser.add_argument('--name', help='Run directory name (default: <model>-<detector>)')
    parser.add_argument('--datasets', nargs='+', choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--max-new-tokens', type=int, default=128)
    parser.add_argument('--max-model-len', type=int, default=24576)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.85)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if not args.model:
        parser.error('--model or GATED_DETECTOR_MODEL is required')
    evaluate(args)


if __name__ == '__main__':
    main()
