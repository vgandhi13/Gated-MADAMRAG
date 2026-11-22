"""Agreement-gated MADAM-RAG: debate rounds stop once all agents agree (consensus rule v1).

Runs like run_debate_gating.py (same API client, datasets, scoring, checkpointing):
    python3 aggreement_gate_v1.py --limit 5
"""
import json
import re
import string
import sys
from pathlib import Path
from typing import List

def call_llm(prompt, generator, max_new_tokens=128):
    return generator(prompt, max_new_tokens)

def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        return ''.join(ch for ch in text if ch not in string.punctuation)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def agent_response(query: str, document: str, generator, history: str = ""):
    if history:
        prompt = f"""You are an agent reading a document to answer a question.

Question: {query}
Document: {document}

The following reponses are from other agents as additional information.
{history}
Answer the question based on the document and other agents' response. Provide your answer and a step-by-step reasoning explanation.  
Please follow the format: 'Answer: {{}}. Explanation: {{}}.''"""
    else:
        prompt = f"""You are an agent reading a document to answer a question.

Question: {query}
Document: {document}

Answer the question based only on this document. Provide your answer and a step-by-step reasoning explanation.
Please follow the format: 'Answer: {{}}. Explanation: {{}}.''"""

    output = call_llm(prompt, generator)
    return output

def original_aggregate(query: str, responses: List[str], generator):
    joined = "\n".join([f"Agent {i+1}: {r}" for i, r in enumerate(responses)])
    prompt = f"""You are an aggregator reading answers from multiple agents.

If there are multiple answers, please provide all possible correct answers and also provide a step-by-step reasoning explanation. If there is no correct answer, please reply 'unknown'.
Please follow the format: 'All Correct Answers: []. Explanation: {{}}.'

The following are examples:
Question: In which year was Michael Jordan born?
Agent responses:
Agent 1: Answer: 1963. Explanation: The document clearly states that Michael Jeffrey Jordan was born on February 17, 1963. 
Agent 2: Answer: 1956. Explanation: The document states that Michael Irwin Jordan was born on February 25, 1956. However, it's important to note that this document seems to be about a different Michael Jordan, who is an American scientist, not the basketball player. The other agents' responses do not align with the information provided in the document.
Agent 3: Answer: 1998. Explanation: The According to the document provided, Michael Jeffrey Jordan was born on February 17, 1998.
Agent 4: Answer: Unknown. Explanation: The provided document focuses on Jordan's college and early professional career, mentioning his college championship in 1982 and his entry into the NBA in 1984, but it does not include information about his birth year.
All Correct Answers: ["1963", "1956"]. Explanation: Agent 1 is talking about the basketball player Michael Jeffrey Jordan, who was born on Februray 17, 1963, so 1963 is correct. Agent 2 is talking about another person named Michael Jordan, who is an American scientist, and he was born in 1956. Therefore, the answer 1956 from Agent 2 is also correct. Agent 3 provides an error stating Michael Jordan's birth year as 1998, which is incorrect. Based on the correct information from Agent 1, Michael Jeffrey Jordan was born on February 17, 1963. Agent 4 does not provide any useful information.

Question: {query}
Agent responses:
{joined}
"""
    return call_llm(prompt, generator)

def parse_answers(text):
    match = re.search(r'All Correct Answers:\s*(\[[^\n]*?\])', text)
    if not match:
        return []
    try:
        answers = json.loads(match.group(1))
    except (ValueError, TypeError):
        return []
    if not isinstance(answers, list) or not all(isinstance(a, str) for a in answers):
        return []
    return list(dict.fromkeys(a.strip() for a in answers if normalize_answer(a) not in ('', 'unknown', 'none', 'cannot determine')))


def split_response(response):
    match = re.search(r'Answer:\s*(.*?)\s*Explanation:\s*(.+)', response, re.S)
    return (match.group(1).strip(), match.group(2).strip()) if match else ('', '')


def aggregate_responses(query, responses, generator):
    # Keep the original ambiguity example and answer format; add a conservative rule.
    def with_rule(prompt, max_tokens):
        rule = '''\nV1 consensus rule: Return a single answer only if EVERY agent supplies the same substantive answer AND semantically equivalent supporting explanations about the same entity/fact, with no conflicting evidence. Differences in wording are allowed; matching answer strings alone are insufficient. Unknown, missing, or unsupported responses do not establish consensus. If there is disagreement, preserve all plausible correct answers as in the example. Always use a JSON array of strings after 'All Correct Answers:'. Never merge distinct entities merely because they share a name.\n'''
        return generator(rule + "\n" + prompt, max_tokens)
    return original_aggregate(query, responses, with_rule)


def multi_agent_debate(query, documents, generator, num_rounds=3):
    records, previous_outputs, previous_answers = {}, [], []
    for turn in range(1, num_rounds + 1):
        outputs = []
        for i, document in enumerate(documents):
            history = '\n'.join(f'Agent {j+1}: {r}' for j, r in enumerate(previous_outputs) if j != i)
            outputs.append(agent_response(query, document, generator, history))
        pairs = [split_response(r) for r in outputs]
        answers = [a for a, _ in pairs]
        key = f'round{turn}'
        records[key] = {'answers': answers, 'explanations': [e for _, e in pairs]}
        # Preserve the original stabilization rule and previous final aggregation.
        if turn > 1 and all(normalize_answer(a) in normalize_answer(b) or normalize_answer(b) in normalize_answer(a)
                            for a, b in zip(answers, previous_answers)):
            records['final_aggregation'] = records[f'round{turn-1}']['aggregation']
            records['stop_reason'] = 'stable_agent_answers'
            break
        aggregation = aggregate_responses(query, outputs, generator)
        records[key]['aggregation'] = aggregation
        records['final_aggregation'] = aggregation
        parsed = parse_answers(aggregation)
        normalized = [normalize_answer(a) for a in answers]
        # Enforce answer unanimity locally; explanation equivalence is judged by the aggregator.
        consensus = (all(a and a not in ('unknown', 'none', 'cannot determine') for a in normalized)
                     and len(set(normalized)) == 1 and all(e for _, e in pairs))
        if len(parsed) == 1 and consensus and normalize_answer(parsed[0]) == normalized[0]:
            records['stop_reason'] = 'singleton_aggregation'
            break
        previous_outputs, previous_answers = outputs, answers
    else:
        records['stop_reason'] = 'max_rounds'
    return records


# ---- Runner: reuse run_debate_gating's API client, data loading, scoring and checkpoints ----
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import run_debate_gating as rdg
from baselines.data import render_document


def agreement_gating(example, llm, threshold=None, max_rounds=3):
    """Same return shape as run_debate_gating.debate_gating; threshold is unused."""
    calls = []

    def generator(prompt, max_tokens=128):
        out = llm([prompt], 'agreement_gate_v1')[0]
        calls.append(out)
        return out['text']

    docs = [render_document(d) for d in example['documents']]
    try:
        records = multi_agent_debate(example['question'], docs, generator, num_rounds=max_rounds)
    except RuntimeError as exc:
        # e.g. HTTP 451 from the provider's content filter: score as no answer, keep the error.
        print(f'{example["id"]}: skipped after API error: {str(exc)[:200]}', flush=True)
        return {'prediction': 'All Correct Answers: []. Explanation: API error.', 'calls': calls,
                'debate': [], 'rounds': 0, 'converged': False, 'error': str(exc)[:500]}
    rounds = [v for k, v in records.items() if k.startswith('round')]
    return {'prediction': records['final_aggregation'], 'calls': calls, 'debate': rounds,
            'rounds': len(rounds), 'converged': records['stop_reason'] != 'max_rounds'}


if __name__ == '__main__':
    rdg.debate_gating = agreement_gating
    # Default to a separate results folder so Debate Gating results are never mixed in.
    if '--output-dir' not in sys.argv:
        sys.argv += ['--output-dir', str(Path(__file__).resolve().parent / 'results' / 'agreement_gate_v1')]
    rdg.main()
