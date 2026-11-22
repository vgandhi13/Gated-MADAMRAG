"""Confidence EARLY STOP: stop after the first round whose mean agent confidence >= threshold.

Each round: agents (with a 'Confidence:' line) -> aggregator. The check runs after EVERY round and
replaces MADAM-RAG's 'agent answers unchanged' rule; capped at max rounds.
"""
from shared import drivers, madam

NAME = 'confidence_early_stop'
KIND = 'early_stop'                 # gate | early_stop
SIGNAL = 'confidence'               # agreement | confidence
USES_THRESHOLD = True


def run(example, llm, cfg):
    return drivers.run_early_stop(
        example, llm, cfg, SIGNAL, drivers.confidence_signal,
        agent_suffix=madam.CONFIDENCE_SUFFIX, with_confidence=True)
