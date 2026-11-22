"""The control flows: the MADAM-RAG reference and one per strategy.

run_madam_rag         original MADAM-RAG (reference): round 1 + aggregator, then rounds 2..max with
                      the baseline stop (bs): stop when no agent changed its answer
run_gate              round 1 -> agreement aggregator -> agree: stop | not: original MADAM-RAG 2..max
run_aggregator_early_stop  MADAM-RAG with a stop aggregator after every round:
                      stop when bs fires OR the aggregator says 'Stop Debate: yes'
run_confidence_debate round 1 original agents; rounds 2..max agents keep an answer (with its reason)
                      or answer 'unknown' (= leave the debate); one aggregator call at the very end
"""
from baselines.data import render_document
from shared import madam


def _result(rounds, calls, final, stop_reason, signal_name):
    return {'prediction': final, 'calls': calls, 'debate': rounds, 'rounds': len(rounds),
            'stop_reason': stop_reason, 'signal': signal_name,
            'stopped_before_max': stop_reason != 'max_rounds'}


def _setup(example):
    return example['question'], [render_document(d) for d in example['documents']]


def decision_signal(rec, decision):
    """The decision field of the aggregator's output ('All Agents Agree' or 'Stop Debate')."""
    yes = madam.parse_decision(rec['aggregation'], decision)
    return yes, {decision[1]: yes}


# ---- 0. MADAM-RAG reference ----------------------------------------------------------------------
def run_madam_rag(example, llm, cfg):
    query, docs = _setup(example)
    rec, calls = madam.run_round(llm, query, docs, [], 'madam_r1')
    rec['round'] = 1
    rounds = [rec]
    final, reason = madam.continue_original(llm, query, docs, rounds, calls, cfg.max_rounds)
    return _result(rounds, calls, final, reason, 'none')


# ---- 1. agreement gate -------------------------------------------------------------------------
def run_gate(example, llm, cfg):
    query, docs = _setup(example)
    rec, calls = madam.run_round(llm, query, docs, [], 'gate_r1',
                                 aggregator=madam.agreement_aggregator_prompt)
    rec['round'] = 1
    fires, rec['signal'] = decision_signal(rec, madam.AGREE)
    rounds = [rec]
    if fires:
        return _result(rounds, calls, rec['aggregation'], 'gate_pass', 'agreement')
    final, reason = madam.continue_original(llm, query, docs, rounds, calls, cfg.max_rounds)
    return _result(rounds, calls, final, reason, 'agreement')


# ---- 2. aggregator early stop ------------------------------------------------------------------
def run_aggregator_early_stop(example, llm, cfg):
    """MADAM-RAG, with the stop aggregator in place of the original one. After every round:
    bs (t >= 2, no agent changed its answer) -> stop, keep the previous aggregation (as MADAM-RAG);
    otherwise the aggregator runs; 'Stop Debate: yes' -> stop with this aggregation."""
    query, docs = _setup(example)
    rounds, calls, previous, final = [], [], [], None
    for t in range(1, cfg.max_rounds + 1):
        rec, new_calls = madam.run_round(llm, query, docs, previous, f'early_r{t}',
                                         aggregate=False)
        calls += new_calls
        rec['round'] = t
        rounds.append(rec)
        if t > 1 and madam.answers_stable(rec['answers'], rounds[-2]['answers']):
            rec['stop'] = 'answers_unchanged'
            return _result(rounds, calls, final, 'stable_agent_answers', 'aggregator')
        agg = llm([madam.stop_aggregator_prompt(query, rec['outputs'])],
                  f'early_r{t}/aggregator')[0]
        calls.append(agg)
        rec['aggregation'] = final = agg['text']
        fires, rec['signal'] = decision_signal(rec, madam.STOP)
        if fires:
            return _result(rounds, calls, final, 'aggregator_stop', 'aggregator')
        previous = rec['outputs']
    return _result(rounds, calls, final, 'max_rounds', 'aggregator')


# ---- 3. confidence debate ----------------------------------------------------------------------
def run_confidence_debate(example, llm, cfg):
    """Round 1: debate agent v1 (original prompt). Rounds 2..max: debate agent v2 (sees peers,
    keeps an answer with its supporting reason, or 'unknown' = leaves the debate, never called again).
    Stop when every agent is unknown, or no agent's answer changed (unknown counts as an answer),
    or at max rounds. Only then does the aggregator run, once, on every agent's latest output.
    """
    query, docs = _setup(example)
    rounds, calls, previous = [], [], []
    reason = 'max_rounds'
    for t in range(1, cfg.max_rounds + 1):
        active = [i for i, a in enumerate(rounds[-1]['answers']) if not madam.is_unknown(a)] \
            if rounds else list(range(len(docs)))
        rec, new_calls = madam.run_round(
            llm, query, docs, previous, f'conf_r{t}', aggregate=False, active=active,
            agent_suffix=madam.UNKNOWN_SUFFIX if t > 1 else '')
        calls += new_calls
        rec['round'] = t
        rec['exited'] = [i for i in active if madam.is_unknown(rec['answers'][i])]
        rounds.append(rec)
        if all(madam.is_unknown(a) for a in rec['answers']):
            reason = 'all_unknown'
            break
        if t > 1 and madam.answers_stable(rec['answers'], rounds[-2]['answers']):
            reason = 'answers_unchanged'
            break
        previous = rec['outputs']
    agg = llm([madam.aggregator_prompt(query, rounds[-1]['outputs'])], 'conf_final/aggregator')[0]
    calls.append(agg)
    rounds[-1]['aggregation'] = agg['text']
    return _result(rounds, calls, agg['text'], reason, 'unknown')
