"""MADAM-RAG building blocks shared by the strategies.

Prompts are NOT copied: they are produced by executing the upstream functions in
`baselines/MADAMRAG/run_madam_rag.py` with a stub `call_llm` that returns the prompt
instead of calling a model. So every "unchanged MADAM-RAG step" is byte-identical to the
original, and the upstream file does not need torch/transformers to be importable.
The only new prompt text: `decision_aggregator_prompt` with `AGREE` (methods 1, 4) or `STOP`
(method 2), and `UNKNOWN_SUFFIX` (methods 3, 4).

Vocabulary used throughout the code and the docs:
  * round      : one pass in which every (still active) document agent answers once
  * gate       : a decision made ONLY after round 1. Pass -> stop. Fail -> run the original,
                 unmodified MADAM-RAG rounds 2..max (original prompts, original stability stop).
  * early stop : an extra stop rule on top of MADAM-RAG's own ("agents' answers did not change"),
                 re-evaluated after EVERY round until one of them fires or max rounds.
  * dropout    : an agent that answers 'unknown' leaves the debate and is not called again.
"""
import ast
from pathlib import Path
import re
import string
import types

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / 'baselines/MADAMRAG/run_madam_rag.py'


def _load_upstream():
    tree = ast.parse(UPSTREAM.read_text())
    funcs = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)
                             and n.name in ('normalize_answer', 'agent_response',
                                            'aggregate_responses')], type_ignores=[])
    module = types.ModuleType('upstream_madam_prompts')
    module.__dict__.update(re=re, string=string, List=list,
                           call_llm=lambda prompt, generator, max_new_tokens=128: prompt)
    exec(compile(funcs, str(UPSTREAM), 'exec'), module.__dict__)
    return module


_up = _load_upstream()
normalize_answer = _up.normalize_answer


def agent_prompt(query, document, history='', suffix=''):
    """Original agent prompt (round 1 when history is empty), optionally with a suffix."""
    return _up.agent_response(query, document, None, history) + suffix


def aggregator_prompt(query, outputs):
    """Original aggregator prompt."""
    return _up.aggregate_responses(query, outputs, None)


# ---- Prompts changed by the new strategies (everything else is upstream) -------------------
# Decision aggregator = the original aggregator prompt with ONE output format: the original fields
# plus one decision field. (instruction, field) of the two decisions:
AGREE = ("Then say whether all agents agree: 'yes' only if every agent gives the same answer about the "
         "same entity, supported by its document (different wording is fine); otherwise 'no'. An agent "
         "that answers unknown or gives no answer does not agree.",
         'All Agents Agree')                                       # method 1, agreement gate
STOP = ("Then say whether the debate can stop now: 'yes' if more debate would not change the correct "
        "answers, for example all agents agree, or every agent's answer is valid and supported by its "
        "document (such as different entities that share a name), or every wrong answer is clearly "
        "refuted by the documents; otherwise 'no'.",
        'Stop Debate')                                             # method 2, aggregator early stop


def decision_aggregator_prompt(query, outputs, decision):
    """Replaces the original aggregator prompt: same instructions and example, one extra field.
    The field comes right after the answer list, so the 128-token output limit cannot cut it off."""
    instruction, field = decision
    joined = '\n'.join(f'Agent {i + 1}: {r}' for i, r in enumerate(outputs))
    return f"""You are an aggregator reading answers from multiple agents.

If there are multiple answers, please provide all possible correct answers and also provide a step-by-step reasoning explanation. If there is no correct answer, please reply 'unknown'.
{instruction}
Please follow the format: 'All Correct Answers: []. {field}: {{yes or no}}. Explanation: {{}}.'

The following are examples:
Question: In which year was Michael Jordan born?
Agent responses:
Agent 1: Answer: 1963. Explanation: The document clearly states that Michael Jeffrey Jordan was born on February 17, 1963. 
Agent 2: Answer: 1956. Explanation: The document states that Michael Irwin Jordan was born on February 25, 1956. However, it's important to note that this document seems to be about a different Michael Jordan, who is an American scientist, not the basketball player. The other agents' responses do not align with the information provided in the document.
Agent 3: Answer: 1998. Explanation: The According to the document provided, Michael Jeffrey Jordan was born on February 17, 1998.
Agent 4: Answer: Unknown. Explanation: The provided document focuses on Jordan's college and early professional career, mentioning his college championship in 1982 and his entry into the NBA in 1984, but it does not include information about his birth year.
All Correct Answers: ["1963", "1956"]. {field}: no. Explanation: Agent 1 is talking about the basketball player Michael Jeffrey Jordan, who was born on Februray 17, 1963, so 1963 is correct. Agent 2 is talking about another person named Michael Jordan, who is an American scientist, and he was born in 1956. Therefore, the answer 1956 from Agent 2 is also correct. Agent 3 provides an error stating Michael Jordan's birth year as 1998, which is incorrect. Based on the correct information from Agent 1, Michael Jeffrey Jordan was born on February 17, 1963. Agent 4 does not provide any useful information.

Question: {query}
Agent responses:
{joined}
"""


def agreement_aggregator_prompt(query, outputs):
    return decision_aggregator_prompt(query, outputs, AGREE)


def stop_aggregator_prompt(query, outputs):
    return decision_aggregator_prompt(query, outputs, STOP)


# Debate agent v2 (methods 3 and 4, rounds >= 2): appended to the original round-2+ prompt.
# Output format is unchanged ('Answer: {}. Explanation: {}.'); the answer is either kept or 'unknown'.
UNKNOWN_SUFFIX = """
Answer 'unknown' only if YOUR document is irrelevant or noisy, or does not contain the answer, and explain why: you then leave the debate. Other agents' answers are never a reason to answer 'unknown'.
Otherwise keep or correct your answer, and in the explanation quote the sentence of your document that supports it. Different entities that share a name can each have a correct answer, so do not give up a well-supported answer only because other agents disagree."""


def split_output(text):
    """Answer/explanation split exactly as upstream does it."""
    answer = text[text.find('Answer: ') + len('Answer: '):text.find('Explanation')].strip()
    explanation = text[text.find('Explanation: ') + len('Explanation: '):]
    return answer, explanation


def parse_decision(text, decision):
    """The aggregator's decision field (last occurrence) is 'yes'. Missing/garbled -> no."""
    m = re.findall(decision[1] + r'\s*:\s*\W*(yes|no)\b', text, flags=re.I)
    return bool(m) and m[-1].lower() == 'yes'


def is_unknown(answer):
    n = normalize_answer(answer)
    return n in ('', 'unknown', 'none', 'na', 'cannot determine') or n.startswith('unknown')


def answers_stable(answers, previous):
    """Upstream stop rule: every agent's normalized answer contains / is contained in its last one."""
    cur, prev = [normalize_answer(a) for a in answers], [normalize_answer(a) for a in previous]
    return all(c in p or p in c for c, p in zip(cur, prev))


# ---- Rounds ------------------------------------------------------------------------------------
def history_for(i, outputs):
    return '\n'.join(f'Agent {j + 1}: {o}' for j, o in enumerate(outputs) if j != i)


def run_round(llm, query, docs, previous_outputs, stage, agent_suffix='', aggregator=aggregator_prompt,
              aggregate=True, active=None):
    """One MADAM-RAG round. Agents run in parallel; the aggregator sees their outputs.

    `active` (default: all agents) are the agents called this round; the others keep their
    previous output, so peers and the aggregator still see every agent's latest answer.
    Returns (record, calls).
    """
    active = range(len(docs)) if active is None else active
    prompts = [agent_prompt(query, docs[i], history_for(i, previous_outputs), agent_suffix)
               for i in active]
    agent_calls = llm(prompts, f'{stage}/agent')
    outputs = list(previous_outputs) or [''] * len(docs)
    for i, c in zip(active, agent_calls):
        outputs[i] = c['text']
    record = {'answers': [split_output(t)[0] for t in outputs], 'outputs': outputs,
              'active': list(active)}
    calls = list(agent_calls)
    if aggregate:
        agg = llm([aggregator(query, outputs)], f'{stage}/aggregator')[0]
        calls.append(agg)
        record['aggregation'] = agg['text']
    return record, calls


def continue_original(llm, query, docs, rounds, calls, max_rounds):
    """Original MADAM-RAG rounds 2..max_rounds, resuming from an already-run round 1.

    Same prompts and the same stop rule as upstream: stop when no agent changed its answer,
    and then the previous round's aggregation is the final one. Returns (final_aggregation, stop_reason).
    """
    final = rounds[-1]['aggregation']
    for t in range(2, max_rounds + 1):
        rec, new_calls = run_round(llm, query, docs, rounds[-1]['outputs'], f'madam_r{t}',
                                   aggregate=False)
        calls += new_calls
        rec['round'] = t
        rounds.append(rec)
        if answers_stable(rec['answers'], rounds[-2]['answers']):
            rec['stop'] = 'answers_unchanged'
            return final, 'stable_agent_answers'
        agg = llm([aggregator_prompt(query, rec['outputs'])], f'madam_r{t}/aggregator')[0]
        calls.append(agg)
        rec['aggregation'] = final = agg['text']
    return final, 'max_rounds'
