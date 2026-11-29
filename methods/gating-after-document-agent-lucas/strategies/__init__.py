from strategies import (madam_rag, agreement_gate, aggregator_early_stop, confidence_debate,
                        gated_confidence_debate)

REGISTRY = {m.NAME: m for m in (madam_rag, agreement_gate, aggregator_early_stop, confidence_debate,
                                gated_confidence_debate)}
