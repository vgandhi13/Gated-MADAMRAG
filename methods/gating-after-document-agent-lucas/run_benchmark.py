#!/usr/bin/env python3
"""Run gating / early-stop strategies on the MADAM-RAG benchmarks (RAMDocs, TriviaQA top-5).

    python3 run_benchmark.py --limit 5                                # all methods, 5 questions each
    python3 run_benchmark.py --methods agreement_gate --datasets ramdocs
    python3 run_benchmark.py --summary-only --output-dir results/Qwen3-8B

Methods (one script each in strategies/):
    madam_rag             unchanged MADAM-RAG, the reference for accuracy and token savings
    agreement_gate        gate after round 1 only: agreement aggregator says all agents agree;
                          on failure the original MADAM-RAG rounds 2..max-rounds run
    aggregator_early_stop MADAM-RAG + after EVERY round the aggregator may stop the debate:
                          stop when no agent changed its answer (bs) OR 'Stop Debate: yes'
    confidence_debate     rounds >= 2: agents keep an answer (with its reason) or say 'unknown' (= leave);
                          stop when all unknown or answers unchanged; one aggregator call at the end
    gated_confidence_debate  round 1 + agreement gate (agree: stop); otherwise confidence_debate's
                          rounds 2..max-rounds and one aggregator call at the end
Needs SILICONFLOW_API_KEY (see ../../scripts/run_gating_benchmark.sh, which also loads .env).
Local GPU instead: LLM_BACKEND=vllm with a running `vllm serve` (see ../../scripts/run_agreement_gate_vllm.sh
and ../../docs/run_agreement_gate_vllm.md); results then default to results/<model>-vllm[-limitN].
"""
import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))      # repo root, for `baselines`
from baselines.data import DATASETS
from shared import harness, report
from shared.llm import BACKEND, ChatAPI
from strategies import REGISTRY


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--methods', nargs='+', choices=list(REGISTRY) + ['all'], default=['all'])
    p.add_argument('--datasets', nargs='+', choices=list(DATASETS), default=list(DATASETS))
    p.add_argument('--limit', type=int, help='first N questions of each dataset')
    p.add_argument('--output-dir', type=Path, help='default: results/<model>[-limitN]')
    p.add_argument('--summary-only', action='store_true')
    p.add_argument('--model', default=os.environ.get('SILICONFLOW_MODEL', 'Qwen/Qwen3-8B'))
    p.add_argument('--max-rounds', type=int, default=3)
    p.add_argument('--max-new-tokens', type=int, default=128)
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--enable-thinking', action='store_true')
    p.add_argument('--thinking-budget', type=int, default=1024)
    p.add_argument('--input-price', type=float, default=0.06, help='USD per 1M input tokens')
    p.add_argument('--output-price', type=float, default=0.06, help='USD per 1M output tokens')
    p.add_argument('--workers', type=int, default=3, help='questions run concurrently')
    p.add_argument('--max-concurrency', type=int, default=6, help='max in-flight API requests')
    p.add_argument('--retries', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args(argv)
    if args.max_rounds < 2 or args.workers < 1 or args.max_concurrency < 1:
        p.error('--max-rounds must be >= 2 (the gate fallback is MADAM-RAG), workers/concurrency >= 1')
    if args.enable_thinking and args.max_new_tokens <= args.thinking_budget:
        p.error('With thinking, --max-new-tokens must exceed --thinking-budget')
    if args.output_dir is None:
        suffix = ('-vllm' if BACKEND == 'vllm' else '') + (f'-limit{args.limit}' if args.limit else '')
        args.output_dir = HERE / 'results' / (args.model.split('/')[-1] + suffix)
    return args


def main(argv=None):
    args = parse_args(argv)
    if not args.summary_only:
        names = list(REGISTRY) if 'all' in args.methods else args.methods
        llm = ChatAPI(args)
        for dataset in args.datasets:
            for name in names:
                harness.evaluate(args, REGISTRY[name], llm, dataset)
    summary = report.summary_markdown(args.output_dir)
    (args.output_dir / 'report.md').write_text(summary + '\n')
    print(summary)


if __name__ == '__main__':
    main()
