"""Numbers for docs/methods_results.html, computed from the 500-question prediction files.

Every method is scored on the same questions: those that no method lost to an API error.
`stats()` returns a flat dict of formatted strings ({{key}} in the template) and `table()`
the rows for the results chart and table.
"""
import json
import re
import statistics as st
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'methods/gating-after-document-agent-lucas/results/Qwen3-8B-limit500'
METHODS = ['madam_rag', 'agreement_gate', 'aggregator_early_stop', 'confidence_debate', 'gated_confidence_debate']
SHORT = {'madam_rag': 'madam', 'agreement_gate': 'gate', 'aggregator_early_stop': 'early',
         'confidence_debate': 'conf', 'gated_confidence_debate': 'gconf'}
NAMES = {'madam_rag': 'MADAM-RAG', 'agreement_gate': '1. Agreement gate',
         'aggregator_early_stop': '2. Aggregator early stop', 'confidence_debate': '3. Confidence debate',
         'gated_confidence_debate': '4. Gated confidence debate'}
DATASETS = {'ramdocs': 'ram', 'triviaqa': 'tqa'}
# Paper Table 1: local vLLM (BF16, GPU cluster) runs of baselines/run.py, 500 questions each.
LOCAL = {'ramdocs': [('No RAG', 1.4, 0.069, 97), ('Standard RAG', 22.6, 0.577, 995), ('MADAM-RAG (local)', 26.8, 0.621, 11724)],
         'triviaqa': [('No RAG', 50.2, 0.511, 105), ('Standard RAG', 77.0, 0.793, 893), ('MADAM-RAG (local)', 75.2, 0.802, 9563)]}


def norm(s):
    s = ''.join(c for c in s.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


def held(answers, target):
    t = norm(target)
    return bool(t) and any(t == norm(a) or t in norm(a) for a in answers)


def load(ds):
    P = {m: {d['id']: d for d in map(json.loads, open(RES / ds / m / 'predictions.jsonl'))} for m in METHODS}
    ids = sorted(set.intersection(*[{i for i, d in P[m].items() if d['stop_reason'] != 'api_error'} for m in METHODS]))
    return P, ids


def mean(xs):
    xs = list(xs)
    return st.mean(xs) if xs else 0.0


def pct(x, d=1):
    return f'{100 * x:.{d}f}%'


def stats():
    S, rows = {}, {}
    for ds, k in DATASETS.items():
        P, ids = load(ds)
        S[f'{k}.n'] = str(len(ids))
        S[f'{k}.dropped'] = str(500 - len(ids))
        base = P['madam_rag']
        rows[ds] = []
        for m in METHODS:
            p, s = P[m], f'{k}.{SHORT[m]}'
            acc = mean(p[i]['scores']['accuracy'] for i in ids)
            tok = mean(p[i]['total_tokens'] for i in ids)
            btok = mean(base[i]['total_tokens'] for i in ids)
            S[s + '.acc'] = pct(acc)
            S[s + '.f1'] = f"{mean(p[i]['scores']['f1'] for i in ids):.3f}"
            S[s + '.rec'] = f"{mean(p[i]['scores']['recall'] for i in ids):.3f}"
            S[s + '.prec'] = f"{mean(p[i]['scores']['precision'] for i in ids):.3f}"
            S[s + '.mis'] = pct(mean(p[i]['scores']['misinformation'] or 0 for i in ids))
            S[s + '.em'] = pct(mean(p[i]['scores']['triviaqa_em'] or 0 for i in ids))
            S[s + '.tok'] = f'{tok:,.0f}'
            S[s + '.dtok'] = f'{100 * (tok / btok - 1):+.0f}%'.replace('-', '−')
            S[s + '.calls'] = f"{mean(p[i]['llm_calls'] for i in ids):.1f}"
            S[s + '.rounds'] = f"{mean(p[i]['rounds'] for i in ids):.2f}"
            S[s + '.nans'] = f"{mean(len(p[i]['predicted_answers']) for i in ids):.2f}"
            S[s + '.win'] = str(sum(p[i]['scores']['accuracy'] > base[i]['scores']['accuracy'] for i in ids))
            S[s + '.loss'] = str(sum(p[i]['scores']['accuracy'] < base[i]['scores']['accuracy'] for i in ids))
            S[s + '.dacc'] = f"{100 * (acc - mean(base[i]['scores']['accuracy'] for i in ids)):+.1f}".replace('-', '−')
            S[s + '.r1'] = pct(mean(p[i]['rounds'] == 1 for i in ids), 0)
            S[s + '.extra'] = str(sum(p[i]['scores']['recall'] == 1 and p[i]['scores']['accuracy'] < 1 for i in ids))
            exits = [sum(len(r.get('exited', [])) for r in p[i]['debate']) for i in ids]
            S[s + '.exits'] = f'{mean(exits):.2f}'
            rows[ds].append({'name': NAMES[m], 'key': SHORT[m], 'acc': round(100 * acc, 1), 'tok': round(tok),
                             'f1': S[s + '.f1'], 'third': S[s + ('.mis' if ds == 'ramdocs' else '.em')],
                             'calls': S[s + '.calls'], 'wl': f"{S[s + '.win']} / {S[s + '.loss']}" if m != 'madam_rag' else '–',
                             'dtok': S[s + '.dtok'] if m != 'madam_rag' else '–'})
        for name, acc, f1, tok in LOCAL[ds]:
            rows[ds].append({'name': name, 'key': 'local', 'acc': acc, 'tok': tok, 'f1': f'{f1:.3f}',
                             'third': '', 'calls': '', 'wl': '', 'dtok': ''})

        # Agent-level analysis: does a gold / planted answer survive the debate among agents?
        for m in ['madam_rag', 'confidence_debate']:
            s = f'{k}.{SHORT[m]}'
            g1, gF, w1, wF, d1, dF = [], [], [], [], [], []
            for i in ids:
                d = P[m][i]
                a1, aF = d['debate'][0]['answers'], d['debate'][-1]['answers']
                distinct = lambda A: len({norm(x) for x in A if norm(x) and 'unknown' not in norm(x)})
                d1.append(distinct(a1)); dF.append(distinct(aF))
                if ds == 'ramdocs':
                    g1.append(mean(held(a1, g) for g in d['gold_answers']))
                    gF.append(mean(held(aF, g) for g in d['gold_answers']))
                    if d['wrong_answers']:
                        w1.append(any(held(a1, w) for w in d['wrong_answers']))
                        wF.append(any(held(aF, w) for w in d['wrong_answers']))
            S[s + '.distinct1'], S[s + '.distinctF'] = f'{mean(d1):.1f}', f'{mean(dF):.1f}'
            if ds == 'ramdocs':
                S[s + '.gold1'], S[s + '.goldF'] = pct(mean(g1)), pct(mean(gF))
                S[s + '.wrong1'], S[s + '.wrongF'] = pct(mean(w1)), pct(mean(wF))
                S[f'{k}.nmis'] = str(len(w1))
                for n in (1, 2, 3):
                    sub = [i for i in ids if len(P[m][i]['gold_answers']) == n]
                    S[f'{s}.acc_g{n}'] = pct(mean(P[m][i]['scores']['accuracy'] for i in sub))
                    S[f'{k}.n_g{n}'] = str(len(sub))
        # Questions where an early stop fired after round 1: compare with method 3 on the same questions.
        for m, key in [('gated_confidence_debate', 'gpass'), ('aggregator_early_stop', 'er1')]:
            sub = [i for i in ids if P[m][i]['rounds'] == 1]
            S[f'{k}.{key}.n'] = str(len(sub))
            for mm in [m, 'confidence_debate', 'madam_rag']:
                S[f'{k}.{key}.{SHORT[mm]}.acc'] = pct(mean(P[mm][i]['scores']['accuracy'] for i in sub))
                S[f'{k}.{key}.{SHORT[mm]}.nans'] = f"{mean(len(P[mm][i]['predicted_answers']) for i in sub):.2f}"
    return S, rows


if __name__ == '__main__':
    S, rows = stats()
    for k, v in S.items():
        print(k, v)
