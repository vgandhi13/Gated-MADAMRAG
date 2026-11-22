"""2. Aggregator EARLY STOP: MADAM-RAG plus an aggregator that may end the debate, every round.

Each round: agents -> baseline stop (bs, MADAM-RAG's own: t >= 2 and no agent changed its answer)
-> otherwise the stop aggregator: answers + 'Stop Debate: yes/no' (e.g. all agents agree, or every
answer is valid). Stop when bs OR the aggregator says yes; capped at max rounds.
"""
from shared import drivers

NAME = 'aggregator_early_stop'
KIND = 'early_stop'                 # baseline | gate | early_stop | dropout
SIGNAL = 'aggregator'               # none | agreement | aggregator | unknown


def run(example, llm, cfg):
    return drivers.run_aggregator_early_stop(example, llm, cfg)
