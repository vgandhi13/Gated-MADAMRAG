"""CPU-only tests: the three strategies against a scripted fake LLM (no API calls).

    python3 methods/gating-after-document-agent-lucas/tests/test_strategies.py
"""
import re
import sys
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from baselines.scoring import parse_answers
from shared import madam
from strategies import REGISTRY


class FakeLLM:
    """Agents answer per round from `agent_answers[round][agent]` (agent = index of its passage);
    a decision aggregator (agreement or stop) says yes per `agrees[round]`.
    Rounds beyond the script repeat its last entry."""

    def __init__(self, agent_answers, agrees=(True,)):
        self.agent_answers, self.agrees = agent_answers, agrees
        self.agent_round = self.agg_round = 0
        self.prompts = []

    @staticmethod
    def pick(seq, i):
        return seq[min(i, len(seq) - 1)]

    def __call__(self, prompts, stage):
        self.prompts += prompts
        texts = []
        if stage.endswith('/aggregator'):
            agree = self.pick(self.agrees, self.agg_round)
            self.agg_round += 1
            field = next((f for f in ('All Agents Agree', 'Stop Debate')
                          if f + ': {yes or no}' in prompts[0]), None)
            texts = ['All Correct Answers: ["Paris"].' +
                     (f' {field}: {"yes" if agree else "no"}.' if field else '') + ' Explanation: ok.']
        else:
            answers = self.pick(self.agent_answers, self.agent_round)
            self.agent_round += 1
            for prompt in prompts:
                i = int(re.search(r'Document: passage-(\d+)', prompt).group(1))   # agent = its document
                texts.append(f'Answer: {answers[i]}. Explanation: doc says so.')
        return [{'text': t, 'stage': stage, 'input_tokens': 10, 'output_tokens': 5,
                 'reasoning_tokens': 0, 'cost_usd': 0, 'finish_reason': 'stop'} for t in texts]


DOCS = [{'id': 'private', 'title': '', 'text': f'passage-{i}', 'answer': 'SECRET'} for i in range(3)]
EXAMPLE = {'question': 'Capital?', 'documents': DOCS}
CFG = types.SimpleNamespace(max_rounds=3)
SAME = [['Paris'] * 3]
CHANGING = [['Paris', 'Rome', 'Oslo'], ['Lyon', 'Bern', 'Kyiv'], ['Nice', 'Riga', 'Baku']]


def run(name, llm):
    return REGISTRY[name].run(EXAMPLE, llm, CFG)


class StrategyTests(unittest.TestCase):
    def test_registry_has_the_four_methods(self):
        self.assertEqual(set(REGISTRY), {'madam_rag', 'agreement_gate', 'aggregator_early_stop',
                                         'confidence_debate', 'gated_confidence_debate'})
        self.assertEqual({m.KIND for m in REGISTRY.values()},
                         {'baseline', 'gate', 'early_stop', 'dropout', 'gate+dropout'})

    # ---- 0. MADAM-RAG reference ----------------------------------------------------------------
    def test_madam_rag_reference(self):
        llm = FakeLLM(SAME)
        r = run('madam_rag', llm)
        # round 1: 3 agents + aggregator; round 2 unchanged -> bs, keep round-1 aggregation.
        self.assertEqual((r['rounds'], len(r['calls']), r['stop_reason']), (2, 7, 'stable_agent_answers'))
        self.assertFalse(any('{yes or no}' in p for p in llm.prompts))     # original prompts only
        r = run('madam_rag', FakeLLM(CHANGING))
        self.assertEqual((r['rounds'], len(r['calls']), r['stop_reason']), (3, 12, 'max_rounds'))

    # ---- 1. agreement gate: decision after round 1 only ------------------------------------
    def test_gate_stops_after_round_1_when_agents_agree(self):
        r = run('agreement_gate', FakeLLM(SAME, agrees=(True,)))
        self.assertEqual((r['rounds'], len(r['calls']), r['stop_reason']), (1, 4, 'gate_pass'))
        self.assertEqual(parse_answers(r['prediction']), (['Paris'], True))   # one format, still scorable

    def test_failed_gate_falls_back_to_original_madam_rag(self):
        # Round 1 reused (n+1 calls); round 2 agents unchanged -> original stop, no 2nd aggregation.
        r = run('agreement_gate', FakeLLM(SAME, agrees=(False,)))
        self.assertEqual((r['rounds'], len(r['calls']), r['stop_reason']),
                         (2, 4 + 3, 'stable_agent_answers'))

    def test_gate_is_not_reevaluated_after_round_1(self):
        # Round 2 would pass, but a gate only acts after round 1: MADAM-RAG runs to max.
        r = run('agreement_gate', FakeLLM(CHANGING, agrees=(False, True, True)))
        self.assertEqual((r['rounds'], r['stop_reason'], len(r['calls'])), (3, 'max_rounds', 12))

    def test_fallback_rounds_use_original_prompts(self):
        llm = FakeLLM(CHANGING, agrees=(False,))
        run('agreement_gate', llm)
        self.assertIn('All Agents Agree', llm.prompts[3])                  # round-1 aggregator only
        self.assertFalse(any('All Agents Agree' in p for p in llm.prompts[4:]))
        round2 = [f'Answer: {a}. Explanation: doc says so.' for a in CHANGING[1]]
        self.assertEqual(llm.prompts[7], madam.aggregator_prompt('Capital?', round2))   # original aggregator

    # ---- 2. aggregator early stop: bs OR aggregator, every round -----------------------------
    def test_aggregator_can_stop_after_round_1(self):
        llm = FakeLLM(CHANGING, agrees=(True,))
        r = run('aggregator_early_stop', llm)
        self.assertEqual((r['rounds'], len(r['calls']), r['stop_reason']), (1, 4, 'aggregator_stop'))
        self.assertIn('Stop Debate: {yes or no}', llm.prompts[3])
        self.assertEqual(parse_answers(r['prediction']), (['Paris'], True))

    def test_aggregator_reevaluates_every_round(self):
        r = run('aggregator_early_stop', FakeLLM(CHANGING, agrees=(False, True)))
        self.assertEqual((r['rounds'], len(r['calls']), r['stop_reason']), (2, 8, 'aggregator_stop'))

    def test_baseline_stop_is_kept(self):
        # Aggregator never says stop, but unchanged answers still stop it at round 2 (as MADAM-RAG):
        # no aggregator call in round 2, the round-1 aggregation is the answer.
        r = run('aggregator_early_stop', FakeLLM(SAME, agrees=(False,)))
        self.assertEqual((r['rounds'], len(r['calls']), r['stop_reason']), (2, 7, 'stable_agent_answers'))
        self.assertEqual(r['prediction'], r['debate'][0]['aggregation'])

    def test_aggregator_early_stop_runs_to_max(self):
        r = run('aggregator_early_stop', FakeLLM(CHANGING, agrees=(False,)))
        self.assertEqual((r['rounds'], len(r['calls']), r['stop_reason']), (3, 12, 'max_rounds'))

    # ---- 3. confidence debate: dropout on 'unknown', aggregator only at the end ----------------
    def test_confidence_debate_stops_when_answers_unchanged(self):
        llm = FakeLLM(SAME)
        r = run('confidence_debate', llm)
        # 3 agents (r1) + 3 agents (r2, unchanged) + 1 final aggregator; no aggregator in between.
        self.assertEqual((r['rounds'], len(r['calls']), r['stop_reason']), (2, 7, 'answers_unchanged'))
        self.assertEqual([c['stage'] for c in r['calls']].count('conf_final/aggregator'), 1)
        self.assertFalse(any(madam.UNKNOWN_SUFFIX in p for p in llm.prompts[:3]))   # v1 = original agent
        self.assertTrue(all(p.endswith(madam.UNKNOWN_SUFFIX) for p in llm.prompts[3:6]))
        self.assertFalse(any('onfidence' in p for p in llm.prompts))              # no confidence score
        self.assertEqual(parse_answers(r['prediction']), (['Paris'], True))

    def test_unknown_agents_leave_the_debate(self):
        script = [['Paris', 'Rome', 'Oslo'], ['Paris', 'unknown', 'Bern'], ['Paris', 'X', 'Kyiv']]
        llm = FakeLLM(script)
        r = run('confidence_debate', llm)
        self.assertEqual(r['debate'][1]['exited'], [1])
        self.assertEqual(r['debate'][2]['active'], [0, 2])                   # agent 2 not called
        self.assertEqual((r['rounds'], len(r['calls']), r['stop_reason']), (3, 3 + 3 + 2 + 1, 'max_rounds'))
        self.assertTrue(madam.is_unknown(r['debate'][2]['answers'][1]))     # carried forward
        final_prompt = llm.prompts[-1]
        self.assertIn('Agent 2: Answer: unknown', final_prompt)               # aggregator sees it

    def test_unknown_counts_as_unchanged_answer(self):
        script = [['Paris', 'Rome', 'Oslo'], ['Paris', 'unknown', 'Oslo'], ['Paris', 'X', 'Oslo']]
        r = run('confidence_debate', FakeLLM(script))
        self.assertEqual((r['rounds'], r['stop_reason']), (3, 'answers_unchanged'))

    def test_all_unknown_stops(self):
        script = [['Paris', 'Rome', 'Oslo'], ['unknown'] * 3]
        r = run('confidence_debate', FakeLLM(script))
        self.assertEqual((r['rounds'], len(r['calls']), r['stop_reason']), (2, 7, 'all_unknown'))

    def test_unknown_only_for_own_document(self):
        self.assertIn("Other agents' answers are never a reason to answer 'unknown'", madam.UNKNOWN_SUFFIX)
        self.assertNotIn('better supported', madam.UNKNOWN_SUFFIX)

    # ---- 4. gated confidence debate: gate after round 1, else the confidence rounds ------------
    def test_gated_confidence_stops_when_agents_agree(self):
        llm = FakeLLM(SAME, agrees=(True,))
        r = run('gated_confidence_debate', llm)
        self.assertEqual((r['rounds'], len(r['calls']), r['stop_reason']), (1, 4, 'gate_pass'))
        self.assertIn('All Agents Agree: {yes or no}', llm.prompts[3])
        self.assertEqual(parse_answers(r['prediction']), (['Paris'], True))

    def test_failed_gate_continues_with_confidence_rounds(self):
        script = [['Paris', 'Rome', 'Oslo'], ['Paris', 'unknown', 'Bern'], ['Paris', 'X', 'Kyiv']]
        llm = FakeLLM(script, agrees=(False,))
        r = run('gated_confidence_debate', llm)
        # r1: 3 agents + gate aggregator; r2: 3 v2 agents; r3: 2 (agent 2 left); 1 final aggregator.
        self.assertEqual((r['rounds'], len(r['calls']), r['stop_reason']), (3, 4 + 3 + 2 + 1, 'max_rounds'))
        self.assertTrue(all(p.endswith(madam.UNKNOWN_SUFFIX) for p in llm.prompts[4:9]))
        self.assertEqual(r['debate'][2]['active'], [0, 2])
        self.assertNotIn('{yes or no}', llm.prompts[-1])                  # final = original aggregator
        self.assertEqual([c['stage'] for c in r['calls']][-1], 'gconf_final/aggregator')

    def test_gated_confidence_stops_when_answers_unchanged(self):
        r = run('gated_confidence_debate', FakeLLM(SAME, agrees=(False,)))
        self.assertEqual((r['rounds'], len(r['calls']), r['stop_reason']), (2, 4 + 3 + 1, 'answers_unchanged'))

    # ---- helpers -----------------------------------------------------------------------------
    def test_prompts_hide_annotations(self):
        llm = FakeLLM(CHANGING, agrees=(False,))
        run('aggregator_early_stop', llm)
        for private in ['private', 'SECRET']:
            self.assertFalse(any(private in p for p in llm.prompts))
        round2_agent1 = llm.prompts[4]            # 3 agents + aggregator in round 1, then agent 1
        self.assertIn('passage-0', round2_agent1)
        self.assertNotIn('passage-1', round2_agent1)                       # peers share answers, not documents
        self.assertIn('Agent 2: Answer: Rome', round2_agent1)

    def test_unchanged_prompts_match_upstream_text(self):
        p = madam.agent_prompt('Q?', 'DOC')
        self.assertTrue(p.startswith('You are an agent reading a document to answer a question.'))
        self.assertIn('Answer the question based only on this document.', p)
        self.assertIn('Agent 1: Answer: 1963.', madam.aggregator_prompt('Q?', ['x']))

    def test_decision_aggregators_only_add_one_field(self):
        # Same text as the original aggregator except the decision instruction, format and example.
        orig = madam.aggregator_prompt('Q?', ['A', 'B']).splitlines()
        for prompt, field in [(madam.agreement_aggregator_prompt, 'All Agents Agree'),
                              (madam.stop_aggregator_prompt, 'Stop Debate')]:
            new = prompt('Q?', ['A', 'B']).splitlines()
            extra = [l for l in new if l not in orig]
            self.assertEqual(len(new), len(orig) + 1)
            self.assertEqual(len(extra), 3)                              # instruction, format, example answer
            self.assertIn(f"All Correct Answers: []. {field}: {{yes or no}}. Explanation: {{}}.", extra[1])
            self.assertTrue(extra[2].startswith(f'All Correct Answers: ["1963", "1956"]. {field}: no. Explanation:'))

    def test_signal_parsing(self):
        self.assertTrue(madam.is_unknown('Unknown.'))
        self.assertFalse(madam.is_unknown('Paris'))
        agree = lambda t: madam.parse_decision(t, madam.AGREE)
        self.assertTrue(agree('All Correct Answers: ["a"]. Explanation: x. All Agents Agree: yes.'))
        self.assertFalse(agree('All Correct Answers: ["a"]. Explanation: x. All Agents Agree: no.'))
        self.assertTrue(agree('... All Agents Agree: **Yes**'))
        self.assertFalse(agree('All Correct Answers: ["a"]'))                     # missing -> debate
        self.assertFalse(agree('Stop Debate: yes'))                               # other field
        self.assertTrue(madam.parse_decision('x. Stop Debate: yes.', madam.STOP))


if __name__ == '__main__':
    unittest.main()
