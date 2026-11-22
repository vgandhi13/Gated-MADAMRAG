"""0. MADAM-RAG reference (unchanged), run through the same API and harness for comparison.

round 1 agents + aggregator; rounds 2..max: agents read peers, stop when no agent changed its
answer (baseline stop, keep the previous aggregation), otherwise aggregate again.
"""
from shared import drivers

NAME = 'madam_rag'
KIND = 'baseline'                   # baseline | gate | early_stop | dropout
SIGNAL = 'none'                     # none | agreement | aggregator | unknown


def run(example, llm, cfg):
    return drivers.run_madam_rag(example, llm, cfg)
