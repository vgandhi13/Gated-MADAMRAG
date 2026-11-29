"""4. Gated CONFIDENCE DEBATE: method 1's gate in front of method 3's debate.

round 1      original agents + agreement aggregator ('All Agents Agree: yes/no')
agree        stop, answer = round-1 aggregation        (n agent calls + 1 aggregator call)
not          confidence rounds 2..max: debate agent v2 keeps its answer + reason or says 'unknown'
             (= leaves the debate); stop when all unknown | no answer changed | max rounds;
             one final (original) aggregator call over every agent's latest output
"""
from shared import drivers

NAME = 'gated_confidence_debate'
KIND = 'gate+dropout'               # baseline | gate | early_stop | dropout | gate+dropout
SIGNAL = 'agreement+unknown'        # none | agreement | aggregator | unknown | agreement+unknown


def run(example, llm, cfg):
    return drivers.run_gated_confidence_debate(example, llm, cfg)
