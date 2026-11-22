"""Confidence GATE: after round 1 only, mean agent confidence >= threshold (default 95).

pass -> stop, answer = round-1 aggregation          (n agent calls + 1 aggregator call)
fail -> run the original MADAM-RAG rounds 2..max with the original stop rule
Adapted from DebateCoder's confidence gate. Agents add a 'Confidence:' line in round 1 only.
"""
from shared import drivers, madam

NAME = 'confidence_gate'
KIND = 'gate'                 # gate | early_stop
SIGNAL = 'confidence'               # agreement | confidence
USES_THRESHOLD = True


def run(example, llm, cfg):
    return drivers.run_gate(
        example, llm, cfg, SIGNAL, drivers.confidence_signal,
        agent_suffix=madam.CONFIDENCE_SUFFIX, with_confidence=True)
