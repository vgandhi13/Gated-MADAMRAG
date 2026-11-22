"""1. Agreement GATE: only the round-1 aggregator prompt is swapped for the agreement aggregator
(same output as the original plus 'All Agents Agree: yes/no').

agree  -> stop, answer = round-1 aggregation        (n agent calls + 1 aggregator call)
differ -> run the original MADAM-RAG rounds 2..max with the original stop rule
Round 1 is not wasted: it is also round 1 of the fallback MADAM-RAG run.
"""
from shared import drivers

NAME = 'agreement_gate'
KIND = 'gate'                       # baseline | gate | early_stop | dropout
SIGNAL = 'agreement'                # none | agreement | aggregator | unknown


def run(example, llm, cfg):
    return drivers.run_gate(example, llm, cfg)
