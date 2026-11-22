"""3. Confidence DEBATE: the debate agent changes, the aggregator runs once at the end.

round 1      debate agent v1 = original MADAM-RAG agent (document only)
rounds 2..max debate agent v2 = sees the other agents' answers and returns either its answer
             + the reason its document supports it, or 'unknown' (= leaves the debate, no more calls)
stop         all agents unknown | no agent's answer changed (unknown counts) | max rounds
final        one aggregator call over every agent's latest output (exited agents included)
"""
from shared import drivers

NAME = 'confidence_debate'
KIND = 'dropout'                    # baseline | gate | early_stop | dropout
SIGNAL = 'unknown'                  # none | agreement | aggregator | unknown


def run(example, llm, cfg):
    return drivers.run_confidence_debate(example, llm, cfg)
