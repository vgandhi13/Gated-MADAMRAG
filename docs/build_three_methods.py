#!/usr/bin/env python3
"""Build docs/three_methods.html (four methods): each diagram next to the code that implements it.

Code panels are read from methods/gating-after-document-agent-lucas/ at build time, so line
numbers always match the files. Diagram nodes are linked to code lines by `LINKS` below, which
locates lines by their text (an assertion fails if the code changes so that a link breaks).

    python3 docs/build_three_methods.py
"""
import ast
import html
import io
from pathlib import Path
import tokenize
import keyword

ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / 'methods/gating-after-document-agent-lucas'
OUT = ROOT / 'docs/three_methods.html'
FILES = {'drivers': 'shared/drivers.py', 'madam': 'shared/madam.py'}
SRC = {k: (METHOD / v).read_text().splitlines() for k, v in FILES.items()}
WRAP_AT = 120


def find(f, text, after=1):
    """1-based number of the first line at or after `after` in file `f` containing `text`."""
    for n in range(after, len(SRC[f]) + 1):
        if text in SRC[f][n - 1]:
            return n
    raise AssertionError(f'{text!r} not found in {FILES[f]} after line {after}')


def span(f, start, end=None, after=1):
    a = find(f, start, after)
    return (f, a, find(f, end, a) if end else a)


def definition(f, name):
    """Line range of a top-level def or assignment (with its directly preceding comment lines,
    except a '# ----' section header)."""
    for node in ast.parse('\n'.join(SRC[f])).body:
        target = getattr(node, 'name', None) or getattr(getattr(node, 'targets', [None])[0], 'id', None)
        if target == name:
            start = node.lineno
            while SRC[f][start - 2].startswith('#') and not SRC[f][start - 2].startswith('# ----'):
                start -= 1
            return (f, start, node.end_lineno)
    raise AssertionError(f'{name} not in {FILES[f]}')


def fn_line(f, fn, text):
    return find(f, text, definition(f, fn)[1])


def in_fn(f, fn, start, end=None):
    a = fn_line(f, fn, start)
    return (f, a, find(f, end, a) if end else a)


# ---- sections: snippets shown in the code panel, and diagram-node -> code links ----------------
SECTIONS = {
    'orig': {
        'snippets': [definition('madam', 'continue_original'), definition('madam', 'run_round')],
        'links': {
            'round': ('One round: every agent answers; from round 2 each also reads its peers\' answers.',
                      [in_fn('madam', 'continue_original', 'rec, new_calls = run_round', "aggregate=False)"),
                       in_fn('madam', 'run_round', 'prompts = [agent_prompt', 'agent_calls = llm(')]),
            'stop': ('Original stop rule: no agent changed its answer, so keep the previous aggregation.',
                     [in_fn('madam', 'continue_original', 'if answers_stable', "return final, 'stable_agent_answers'")]),
            'agg': ('Aggregator runs after every round that did not stop.',
                    [in_fn('madam', 'continue_original', 'agg = llm([aggregator_prompt', "rec['aggregation'] = final")]),
            'loop': ('Rounds 2..max_rounds (3).',
                     [in_fn('madam', 'continue_original', 'for t in range(2')]),
            'out': ('Final answer: the last aggregation.',
                    [in_fn('madam', 'continue_original', "return final, 'max_rounds'")]),
        },
    },
    'gate': {
        'snippets': [definition('drivers', 'run_gate'), definition('drivers', 'decision_signal'),
                     definition('madam', 'AGREE'), definition('madam', 'agreement_aggregator_prompt'),
                     definition('madam', 'decision_aggregator_prompt'), definition('madam', 'parse_decision'),
                     definition('madam', 'continue_original')],
        'links': {
            'round': ('Round 1: original agents, document only.',
                      [in_fn('drivers', 'run_gate', 'rec, calls = madam.run_round', 'aggregator=')]),
            'agg': ('The only change: the round-1 aggregator prompt is swapped for agreement_aggregator_prompt = the original prompt with one extra field. One output format: "All Correct Answers: []. All Agents Agree: {yes or no}. Explanation: {}."',
                    [in_fn('drivers', 'run_gate', 'aggregator=madam.agreement_aggregator_prompt'),
                     definition('madam', 'AGREE'), definition('madam', 'agreement_aggregator_prompt'),
                     definition('madam', 'decision_aggregator_prompt')]),
            'decide': ('Read the "All Agents Agree" field of that one output. Missing or garbled counts as "no" (keep debating).',
                       [in_fn('drivers', 'run_gate', 'fires, rec['),
                        definition('drivers', 'decision_signal'), definition('madam', 'parse_decision')]),
            'yes': ('Agree: the gate passes. Stop after round 1 and return the round-1 aggregation (n + 1 calls).',
                    [in_fn('drivers', 'run_gate', 'if fires:', "'gate_pass'")]),
            'fallback': ('Disagree: unmodified MADAM-RAG rounds 2..3, reusing round 1, with the original stop rule and prompts.',
                         [in_fn('drivers', 'run_gate', 'final, reason = madam.continue_original'),
                          definition('madam', 'continue_original')]),
            'out': ('Final answer list.',
                    [in_fn('drivers', 'run_gate', "return _result(rounds, calls, final")]),
        },
    },
    'early': {
        'snippets': [definition('drivers', 'run_aggregator_early_stop'), definition('drivers', 'decision_signal'),
                     definition('madam', 'STOP'), definition('madam', 'stop_aggregator_prompt'),
                     definition('madam', 'decision_aggregator_prompt'), definition('madam', 'parse_decision'),
                     definition('madam', 'answers_stable')],
        'links': {
            'round': ('Round t: original agents; from round 2 they read the previous round\'s outputs.',
                      [in_fn('drivers', 'run_aggregator_early_stop', 'rec, new_calls = madam.run_round', 'aggregate=False)')]),
            'bs': ('Baseline stop (bs), kept from MADAM-RAG: from round 2, if no agent changed its answer, stop and keep the previous aggregation. No aggregator call this round.',
                   [in_fn('drivers', 'run_aggregator_early_stop', 'if t > 1 and madam.answers_stable', "'stable_agent_answers'"),
                    definition('madam', 'answers_stable')]),
            'agg': ('Otherwise the stop aggregator runs: the original aggregator prompt with one extra field, "Stop Debate: {yes or no}". It says yes when more debate would not change the correct answers (e.g. all agents agree, or every answer is valid).',
                    [in_fn('drivers', 'run_aggregator_early_stop', 'agg = llm([madam.stop_aggregator_prompt', "rec['aggregation'] = final"),
                     definition('madam', 'STOP'), definition('madam', 'stop_aggregator_prompt'),
                     definition('madam', 'decision_aggregator_prompt')]),
            'decide': ('Read the "Stop Debate" field. Missing or garbled counts as "no".',
                       [in_fn('drivers', 'run_aggregator_early_stop', 'fires, rec['),
                        definition('drivers', 'decision_signal'), definition('madam', 'parse_decision')]),
            'yes': ('Aggregator says stop: return this round\'s aggregation.',
                    [in_fn('drivers', 'run_aggregator_early_stop', 'if fires:', "'aggregator_stop'")]),
            'loop': ('Neither stop fired: next round.',
                     [in_fn('drivers', 'run_aggregator_early_stop', 'for t in range('),
                      in_fn('drivers', 'run_aggregator_early_stop', "previous = rec['outputs']")]),
            'max': ('Round 3 reached: return the last aggregation.',
                    [in_fn('drivers', 'run_aggregator_early_stop', "'max_rounds', 'aggregator')")]),
        },
    },
    'conf': {
        'snippets': [definition('drivers', 'run_confidence_debate'), definition('drivers', 'continue_confidence'),
                     definition('madam', 'UNKNOWN_SUFFIX'), definition('madam', 'is_unknown'),
                     definition('madam', 'answers_stable')],
        'links': {
            'r1': ('Round 1: debate agent v1 = the original agent prompt, document only. No aggregator.',
                   [in_fn('drivers', 'run_confidence_debate', 'rec, calls = madam.run_round')]),
            'rt': ('Rounds 2-3: debate agent v2 = original round-2 prompt (peers\' answers) + UNKNOWN_SUFFIX. Same output format as the original agent: an answer with the sentence of its document that supports it, or "unknown" with why. "unknown" only if its OWN document is irrelevant or lacks the answer; other agents\' answers are never a reason. Only active agents are called.',
                   [in_fn('drivers', 'continue_confidence', 'rec, new_calls = madam.run_round', 'agent_suffix=madam.UNKNOWN_SUFFIX)'),
                    definition('madam', 'UNKNOWN_SUFFIX')]),
            'exit': ('An agent whose latest answer is unknown is out: it is left out of `active` and never called again. Its last output still reaches peers and the aggregator.',
                     [in_fn('drivers', 'continue_confidence', 'rounds[0].update(', 'if madam.is_unknown(a)])'),
                      in_fn('drivers', 'continue_confidence', 'active = [i for i'),
                      in_fn('drivers', 'continue_confidence', 'rec.update(round=t'),
                      definition('madam', 'is_unknown')]),
            'skip': ('Every agent unknown (checked after each round, round 1 included): nothing left to debate, go straight to the aggregator.',
                     [in_fn('drivers', 'continue_confidence', 'if all(madam.is_unknown', 'break')]),
            'check': ('After each round: stop if all agents are unknown, or no agent\'s answer changed since the round before (an exited agent keeps "unknown", so it counts as unchanged), or round 3 was the last.',
                      [in_fn('drivers', 'continue_confidence', 'if all(madam.is_unknown', 'break'),
                       in_fn('drivers', 'continue_confidence', 'if t > 2 and madam.answers_stable', 'break'),
                       in_fn('drivers', 'continue_confidence', 'if t > cfg.max_rounds', 'break'),
                       definition('madam', 'answers_stable')]),
            'loop': ('Continue: next round with the remaining agents.',
                     [in_fn('drivers', 'continue_confidence', 'for t in range('),
                      in_fn('drivers', 'continue_confidence', 'rounds.append(rec)')]),
            'agg': ('Aggregator runs once, at the end, on every agent\'s latest output (exited agents included). Original aggregator prompt.',
                    [in_fn('drivers', 'continue_confidence', 'agg = llm([madam.aggregator_prompt', 'return _result(')]),
        },
    },
    'gconf': {
        'snippets': [definition('drivers', 'run_gated_confidence_debate'), definition('drivers', 'continue_confidence'),
                     definition('drivers', 'decision_signal'), definition('madam', 'AGREE'),
                     definition('madam', 'UNKNOWN_SUFFIX')],
        'links': {
            'round': ('Round 1: original agents, document only (same as methods 1 and 3).',
                      [in_fn('drivers', 'run_gated_confidence_debate', 'rec, calls = madam.run_round', 'aggregator=')]),
            'agg': ('Method 1\'s agreement aggregator: original prompt + one field, "All Correct Answers: []. All Agents Agree: {yes or no}. Explanation: {}."',
                    [in_fn('drivers', 'run_gated_confidence_debate', 'aggregator=madam.agreement_aggregator_prompt'),
                     definition('madam', 'AGREE')]),
            'decide': ('Read the "All Agents Agree" field. Missing or garbled counts as "no".',
                       [in_fn('drivers', 'run_gated_confidence_debate', 'fires, rec['),
                        definition('drivers', 'decision_signal')]),
            'yes': ('Agree: the gate passes. Stop after round 1 with the round-1 aggregation (n + 1 calls).',
                    [in_fn('drivers', 'run_gated_confidence_debate', 'if fires:', "'gate_pass'")]),
            'fallback': ('Disagree: method 3\'s confidence rounds continue from this round 1. Debate agent v2 keeps its answer with the supporting sentence or says "unknown" (own document only) and leaves; stop when all unknown, no answer changed, or round 3.',
                         [in_fn('drivers', 'run_gated_confidence_debate', 'return continue_confidence('),
                          definition('drivers', 'continue_confidence'), definition('madam', 'UNKNOWN_SUFFIX')]),
            'final': ('One final aggregator (original prompt) over every agent\'s latest output.',
                      [in_fn('drivers', 'continue_confidence', 'agg = llm([madam.aggregator_prompt', 'return _result(')]),
        },
    },
}


# ---- python -> highlighted html lines ---------------------------------------------------------
def highlight(f):
    lines = SRC[f]
    cls = [[''] * (len(l) + 1) for l in lines]
    text = '\n'.join(lines) + '\n'
    builtins = {'range', 'len', 'list', 'enumerate', 'all', 'zip', 'min', 'float', 'sum', 'bool'}
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        kind = {tokenize.COMMENT: 'c', tokenize.STRING: 's', tokenize.NUMBER: 'n'}.get(tok.type)
        if tok.type == tokenize.NAME:
            kind = 'k' if keyword.iskeyword(tok.string) else 'b' if tok.string in builtins else None
        if hasattr(tokenize, 'FSTRING_START') and tok.type in (tokenize.FSTRING_START, tokenize.FSTRING_MIDDLE,
                                                               tokenize.FSTRING_END):
            kind = 's'
        if not kind:
            continue
        (r1, c1), (r2, c2) = tok.start, tok.end
        for r in range(r1, r2 + 1):
            a = c1 if r == r1 else 0
            b = c2 if r == r2 else len(lines[r - 1])
            for c in range(a, b):
                cls[r - 1][c] = kind
    out = []
    for line, cl in zip(lines, cls):
        parts, cur, buf = [], None, ''
        for ch, k in zip(line, cl):
            if k != cur and buf:
                parts.append((cur, buf)); buf = ''
            cur = k; buf += ch
        if buf:
            parts.append((cur, buf))
        out.append(''.join(f'<span class="t{k}">{html.escape(s)}</span>' if k else html.escape(s)
                           for k, s in parts))
    return out


HL = {f: highlight(f) for f in FILES}


def code_panel(sec):
    keys_at = {}
    for key, (_, ranges) in SECTIONS[sec]['links'].items():
        for f, a, b in ranges:
            for n in range(a, b + 1):
                keys_at.setdefault((f, n), []).append(key)
    blocks = []
    for f, a, b in SECTIONS[sec]['snippets']:
        rows = []
        for n in range(a, b + 1):
            ks = keys_at.get((f, n), [])
            attr = f' data-k="{" ".join(ks)}"' if ks else ''
            rows.append(f'<span class="ln{" lk" if ks else ""}"{attr}><i>{n}</i>{HL[f][n - 1] or " "}</span>')
        wrap = ' wrap' if any(len(l) > WRAP_AT for l in SRC[f][a - 1:b]) else ''   # long prompt lines wrap
        blocks.append(f'<div class="snip{wrap}"><div class="fname">{FILES[f]} <span>lines {a}–{b}</span></div>'
                      f'<pre><code>{"".join(rows)}</code></pre></div>')
    for (f, n), ks in keys_at.items():
        assert any(sf == f and sa <= n <= sb for sf, sa, sb in SECTIONS[sec]['snippets']), (sec, ks, f, n)
    return '\n'.join(blocks)


def captions(sec):
    out = {}
    for key, (text, ranges) in SECTIONS[sec]['links'].items():
        where = ', '.join(f'{FILES[f].split("/")[-1]}:{a}' + (f'–{b}' if b > a else '') for f, a, b in ranges)
        out[key] = {'text': text, 'where': where}
    return out


def main():
    import json
    page = (Path(__file__).with_name('three_methods.template.html')).read_text()
    for sec in SECTIONS:
        page = page.replace(f'<!--CODE:{sec}-->', code_panel(sec))
    page = page.replace('/*CAPTIONS*/{}', json.dumps({s: captions(s) for s in SECTIONS}, ensure_ascii=False))
    OUT.write_text(page)
    print(f'wrote {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
