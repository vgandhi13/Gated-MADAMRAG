#!/usr/bin/env python3
"""Build docs/methods_results.html: MADAM-RAG baseline, 500-question results, the four methods
ranked by accuracy (diagram + linked code), why the best one wins, and the earlier methods.

Reuses build_three_methods.py: its code highlighter, its diagram <-> code links, and the diagrams
in three_methods.template.html, so line numbers always match the files. Legacy methods are added here.

    python3 docs/build_methods_results.py
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_three_methods as bm  # noqa: E402

DOCS = Path(__file__).resolve().parent
OUT = DOCS / 'methods_results.html'

# ---- legacy files ------------------------------------------------------------------------------
for key, rel in {'rdg': 'legacy/run_debate_gating.py', 'v1': 'legacy/agreement_gate_v1.py',
                 'cg2': 'legacy/confidence_gate_v2.py', 'ces2': 'legacy/confidence_early_stop_v2.py'}.items():
    bm.FILES[key] = rel
    bm.SRC[key] = (bm.METHOD / rel).read_text().splitlines()
    bm.HL[key] = bm.highlight(key)

D, I = bm.definition, bm.in_fn
bm.SECTIONS['dc'] = {
    'snippets': [D('rdg', 'debate_gating'), D('rdg', 'gate_confidence'), D('rdg', 'CONFIDENCE_SCALE'),
                 D('rdg', 'REPLY_FORMAT')],
    'links': {
        'r1': ('Round 1: own prompt (not MADAM-RAG\'s). Each agent reads its document and replies Answer / Evidence / Confidence 0-100.',
               [I('rdg', 'debate_gating', 'outputs = llm([ANSWER_PROMPT', "'debate_gating/answer')"),
                D('rdg', 'REPLY_FORMAT')]),
        'gate': ('Gate score: mean confidence of the agents that gave an answer (unknown agents abstain). The scale tells agents that 95-100 means "stated explicitly in the document".',
                 [I('rdg', 'debate_gating', 'confidence = gate_confidence(replies)'),
                  D('rdg', 'gate_confidence'), D('rdg', 'CONFIDENCE_SCALE')]),
        'stop': ('Stop when the mean confidence is at least 95, or at round 3. Checked after every round, so it is an early stop as well as a gate.',
                 [I('rdg', 'debate_gating', 'if confidence >= threshold', 'break')]),
        'debate': ('Debate round: each agent sees its own reply and the peers\' answers, evidence and confidence, keeps or changes its answer, and re-rates its confidence.',
                   [I('rdg', 'debate_gating', 'prompts = [DEBATE_PROMPT.format(', "'debate_gating/debate')")]),
        'fuse': ('One fuse call merges the final replies into the answer list.',
                 [I('rdg', 'debate_gating', 'fused = llm([FUSE_PROMPT', 'calls.append(fused)')]),
        'out': ('Final answer list.', [I('rdg', 'debate_gating', "return {'prediction': fused")]),
    },
}
bm.SECTIONS['v1'] = {
    'snippets': [D('v1', 'multi_agent_debate')],
    'links': {
        'round': ('Round t: the original MADAM-RAG agents.',
                  [I('v1', 'multi_agent_debate', 'for i, document in enumerate(documents):', 'outputs.append(agent_response')]),
        'bs': ('MADAM-RAG\'s own stop, kept: answers unchanged since the previous round.',
               [I('v1', 'multi_agent_debate', 'if turn > 1 and all(', "records['stop_reason'] = 'stable_agent_answers'")]),
        'agg': ('Original aggregator after every round that did not stop.',
                [I('v1', 'multi_agent_debate', 'aggregation = aggregate_responses(', "records['final_aggregation'] = aggregation")]),
        'cons': ('Consensus rule, checked every round: all agents give the same non-unknown answer string AND the aggregator returns exactly that one answer.',
                 [I('v1', 'multi_agent_debate', 'parsed = parse_answers(aggregation)', "records['stop_reason'] = 'singleton_aggregation'")]),
        'loop': ('Neither rule fired: next round, up to 3.',
                 [I('v1', 'multi_agent_debate', 'for turn in range(1'),
                  I('v1', 'multi_agent_debate', 'previous_outputs, previous_answers = outputs, answers')]),
    },
}
cg2 = ('cg2', 1, len(bm.SRC['cg2']))
ces2 = ('ces2', 1, len(bm.SRC['ces2']))
bm.SECTIONS['v2'] = {
    'snippets': [cg2, ces2],
    'links': {
        'conf': ('Agents add a "Confidence:" line (CONFIDENCE_SUFFIX, since removed from shared/).',
                 [bm.span('cg2', 'agent_suffix=madam.CONFIDENCE_SUFFIX'), bm.span('ces2', 'agent_suffix=madam.CONFIDENCE_SUFFIX')]),
        'gate': ('Gate version: only after round 1. Mean confidence >= 95 -> stop with the round-1 aggregation.',
                 [bm.span('cg2', 'Confidence GATE', 'fail ->'), bm.span('cg2', 'return drivers.run_gate(')]),
        'early': ('Early-stop version: the same check after every round, replacing MADAM-RAG\'s "answers unchanged" rule.',
                  [bm.span('ces2', 'Confidence EARLY STOP', 'replaces MADAM-RAG'), bm.span('ces2', 'return drivers.run_early_stop(')]),
        'fallback': ('Gate failed: original MADAM-RAG rounds 2-3.', [bm.span('cg2', 'fail -> run the original')]),
    },
}


def figure(old, sec):
    m = re.search(r'(<div class="fig">(?:(?!<div class="fig">).)*?<!--CODE:%s--></div>\n</div>)' % sec, old, re.S)
    assert m, sec
    return m.group(1)


def main():
    from results_stats import stats
    S, rows = stats()

    def sub(m):
        assert m.group(1) in S, f'unknown stat {m.group(1)}'
        return S[m.group(1)]
    old = (DOCS / 'three_methods.template.html').read_text()
    # Stats first, so {{...}} inside the code panels (prompt f-strings) is never touched.
    page = re.sub(r'\{\{([\w.]+)\}\}', sub, (DOCS / 'methods_results.template.html').read_text())
    page = page.replace('/*ROWS*/{}', json.dumps(rows, ensure_ascii=False))
    style = old[old.index('<style>'):old.index('</style>') + len('</style>')]
    script = old[old.index('<script>'):]
    page = page.replace('<!--STYLE-->', style).replace('<!--SCRIPT-->', script)
    for sec in ['orig', 'gate', 'early', 'conf', 'gconf']:
        page = page.replace(f'<!--FIG:{sec}-->', figure(old, sec))
    for sec in bm.SECTIONS:
        page = page.replace(f'<!--CODE:{sec}-->', bm.code_panel(sec))
    page = page.replace('/*CAPTIONS*/{}', json.dumps({s: bm.captions(s) for s in bm.SECTIONS}, ensure_ascii=False))
    assert '<!--FIG:' not in page and '<!--CODE:' not in page
    OUT.write_text(page)
    print(f'wrote {OUT.relative_to(bm.ROOT)}')


if __name__ == '__main__':
    main()
