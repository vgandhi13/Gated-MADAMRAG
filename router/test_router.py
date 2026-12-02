"""CPU-only checks for detector prompts, Yes/No scoring, and offline routing."""
import math
import unittest

from baselines.data import load_examples
from router.compose import auroc, metrics, reference_rows, route
from router.detectors import build_clef_record, build_llm_prompt, yes_no_probability


def row(acc, tokens):
    return {'scores': {'accuracy': acc, 'precision': acc, 'recall': acc, 'f1': acc},
            'total_tokens': tokens}


class RouterTests(unittest.TestCase):
    def test_no_labels_reach_detectors(self):
        for e in load_examples('ramdocs')[:50]:
            texts = [build_llm_prompt(e['question'], e['documents']),
                     build_llm_prompt(e['question'], e['documents'], reason=True),
                     str(build_clef_record(e['question'], e['documents']))]
            record = build_clef_record(e['question'], e['documents'])
            self.assertEqual(set(record), {'state', 'questions'})
            for doc in record['state']['documents']:
                self.assertEqual(set(doc), {'document', 'text'})
            for text in texts:
                self.assertIn(e['question'], text)
                for label in ['correct', 'misinfo', 'noise']:
                    self.assertNotIn(f"'type': '{label}'", text)
                for answer in e['wrong_answers']:
                    # Wrong answers may appear inside passages, never as metadata.
                    if not any(answer in d['text'] for d in e['documents']):
                        self.assertNotIn(answer, text)
            self.assertEqual(text.count("'document':"), len(e['documents']))

    def test_question_variants(self):
        e = load_examples('ramdocs')[0]
        self.assertIn('disagree', build_llm_prompt(e['question'], e['documents']))
        self.assertIn('Would a debate help', build_llm_prompt(e['question'], e['documents'],
                                                              which='debate'))
        self.assertEqual(list(build_clef_record(e['question'], e['documents'])['questions']),
                         ['conflict'])

    def test_yes_no_probability(self):
        p, yes, no, missing = yes_no_probability({'Yes': math.log(0.6), ' No': math.log(0.2),
                                                  'Maybe': math.log(0.1)})
        self.assertAlmostEqual(p, 0.75)
        self.assertEqual(missing, [])
        p, _, _, missing = yes_no_probability({'No': math.log(0.9), 'The': math.log(0.05)})
        self.assertEqual(missing, ['yes'])
        self.assertAlmostEqual(p, 0.05 / 0.95)

    def test_routing_and_cost(self):
        srag = {'a': row(1, 100), 'b': row(0, 100)}
        madam = {'a': row(0, 1000), 'b': row(1, 1000)}
        dets = {'a': {'p_conflict': 0.2, 'total_tokens': 10},
                'b': {'p_conflict': 0.9, 'total_tokens': 10}}
        rows = route(dets, srag, madam, 0.5)
        m = metrics(rows, 1000, srag, madam)
        self.assertEqual(m['accuracy'], 100)
        self.assertEqual(m['debate_rate'], 50)
        self.assertEqual(m['mean_total_tokens'], (110 + 1010) / 2)
        self.assertEqual(m['random_routing_accuracy'], 50)
        self.assertEqual(metrics(route(dets, srag, madam, 0.0), 1000, srag, madam)['debate_rate'], 100)
        refs = reference_rows(srag, madam)
        self.assertEqual(refs['oracle_router']['accuracy'], 100)
        self.assertEqual(refs['madam_rag']['relative_cost'], 100)

    def test_auroc(self):
        self.assertEqual(auroc([0.9, 0.8, 0.1], [1, 1, 0]), 1.0)
        self.assertEqual(auroc([0.5, 0.5], [1, 0]), 0.5)
        self.assertIsNone(auroc([0.1], [1]))


if __name__ == '__main__':
    unittest.main()
