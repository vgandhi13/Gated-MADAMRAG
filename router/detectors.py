"""Pre-debate router detectors. Each returns P(yes) for (question, documents), where the
yes/no question is either "do the documents conflict?" (default; the detector can judge it
from the text it sees) or "would debate help?" (asks it to predict an unseen pipeline).

Only the question and the rendered passage text reach a detector; gold answers,
wrong answers, and RAMDocs evidence-type labels never do.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from baselines.data import render_document

CONFLICT_QUESTION = ('Do the retrieved documents disagree about the answer to the question, '
                     'for example by supporting different answers or by containing '
                     'misleading or incorrect information?')
DEBATE_QUESTION = ('Would a debate help answer the question correctly? In a debate, separate '
                   'agents each read one document and argue for its answer, and an aggregator '
                   'reconciles them over several rounds. This costs far more than reading all '
                   'documents once, and helps only when a single read is likely to give a wrong '
                   'or incomplete answer, for example because the documents conflict, contain '
                   'misleading information, or support several different valid answers.')
QUESTIONS = {
    'debate': (DEBATE_QUESTION, {
        'true': 'A debate is likely to give a more accurate answer than reading all documents once.',
        'false': 'Reading all documents once is enough to answer correctly.'}),
    'conflict': (CONFLICT_QUESTION, {
        'true': 'The documents disagree or contain conflicting information.',
        'false': 'The documents agree on the answer.'}),
}
YES_NO_INSTRUCTION = 'Answer with only Yes or No.'
REASON_INSTRUCTION = ('First explain your reasoning in at most two sentences. Then end with '
                      'exactly "Answer: Yes" or "Answer: No".')


def build_llm_prompt(question, documents, reason=False, which='conflict'):
    passages = '\n\n'.join(f'Document {i + 1}: {render_document(doc)}'
                            for i, doc in enumerate(documents))
    instruction = REASON_INSTRUCTION if reason else YES_NO_INSTRUCTION
    return (f'You are given a question and retrieved documents. {QUESTIONS[which][0]} '
            f'{instruction}\n\nQuestion: {question}\n\n{passages}')


def build_clef_record(question, documents, which='conflict'):
    return {
        'state': {'question': question,
                  'documents': [{'document': i + 1, 'text': render_document(doc)}
                                for i, doc in enumerate(documents)]},
        'questions': {which: {'type': 'noul', 'instructions': QUESTIONS[which][0],
                              'criteria': QUESTIONS[which][1]}},
    }


def yes_no_probability(logprobs):
    """P(Yes) renormalized over Yes/No from one position's top-k logprobs.

    `logprobs` maps decoded token text to logprob. A label missing from the top-k is
    bounded by the smallest returned logprob, and flagged.
    """
    best = {'yes': None, 'no': None}
    for text, value in logprobs.items():
        key = text.strip().lower()
        if key in best and (best[key] is None or value > best[key]):
            best[key] = value
    floor = min(logprobs.values())
    missing = [k for k, v in best.items() if v is None]
    yes = best['yes'] if best['yes'] is not None else floor
    no = best['no'] if best['no'] is not None else floor
    return 1 / (1 + math.exp(no - yes)), yes, no, missing


class LLMDetector:
    """Qwen chat model scored by Yes/No logprobs (optionally after brief reasoning)."""
    def __init__(self, args):
        if not os.environ.get('SLURM_JOB_ID'):
            raise RuntimeError('GPU inference must run inside a Slurm allocation')
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        self.reason = args.detector == 'reason'
        self.which = args.question
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        self.max_model_len = args.max_model_len
        self.max_new_tokens = args.max_new_tokens if self.reason else 1
        kwargs = {}
        # Read config.json directly: transformers 4.57 lacks qwen3_5 (vLLM ships its own).
        config = json.loads((Path(args.model) / 'config.json').read_text())
        if 'ForConditionalGeneration' in config['architectures'][0]:
            kwargs['limit_mm_per_prompt'] = {'image': 0, 'video': 0}  # text only
        self.llm = LLM(model=args.model, tokenizer=args.model, dtype='bfloat16',
                       seed=args.seed, max_model_len=args.max_model_len,
                       max_num_seqs=args.batch_size,
                       gpu_memory_utilization=args.gpu_memory_utilization,
                       enable_prefix_caching=True, disable_log_stats=True,
                       generation_config='vllm', **kwargs)
        self.sampling = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1,
                                       max_tokens=self.max_new_tokens, seed=args.seed,
                                       logprobs=20)

    def detect(self, examples):
        prompts = [build_llm_prompt(e['question'], e['documents'], self.reason, self.which) for e in examples]
        token_ids = [self.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': p}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False) for p in prompts]
        for ids in token_ids:
            if len(ids) + self.max_new_tokens > self.max_model_len:
                raise ValueError(f'{len(ids)} prompt tokens exceed context; no truncation')
        outputs = self.llm.generate([{'prompt_token_ids': ids} for ids in token_ids],
                                    self.sampling, use_tqdm=False)
        results = []
        for prompt, output in zip(prompts, outputs):
            completion = output.outputs[0]
            steps = [{self.tokenizer.decode([tid]): lp.logprob for tid, lp in step.items()}
                     for step in completion.logprobs]
            # Score the last generated Yes/No token (the first token without reasoning).
            position = next((i for i in reversed(range(len(steps)))
                             if self.tokenizer.decode([completion.token_ids[i]]).strip().lower()
                             in {'yes', 'no'}), None)
            if position is None:
                p, yes, no, missing = None, None, None, ['yes', 'no']
            else:
                p, yes, no, missing = yes_no_probability(steps[position])
            results.append({
                'p_conflict': p, 'yes_logprob': yes, 'no_logprob': no,
                'missing_labels': missing, 'text': completion.text.strip(),
                'input_tokens': len(output.prompt_token_ids),
                'output_tokens': len(completion.token_ids),
                'finish_reason': completion.finish_reason,
                'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
            })
        return results


class ClefDetector:
    """Clef-flash joint schema head: one prefill pass, P(true) for a noul field."""
    def __init__(self, args):
        if not os.environ.get('SLURM_JOB_ID'):
            raise RuntimeError('GPU inference must run inside a Slurm allocation')
        import torch
        sys.path.insert(0, args.model)
        import joint_schema_model as clef
        self.torch, self.clef = torch, clef
        self.max_length = args.max_model_len
        self.which = args.question
        self.model, self.processor = clef.load_release_model(args.model, device='cuda')

    def detect(self, examples):
        encoded = []
        for e in examples:
            record = build_clef_record(e['question'], e['documents'], self.which)
            item = self.clef.encode_record(self.processor.tokenizer, record,
                                           max_length=self.max_length, processor=self.processor)
            # encode_record silently truncates the state at max_length; refuse instead.
            if len(item.input_ids) >= self.max_length:
                raise ValueError(f'{e["id"]}: Clef input reached {self.max_length} tokens')
            encoded.append((record, item))
        batch = self.clef.collate_records([item for _, item in encoded],
                                          self.processor.tokenizer.pad_token_id,
                                          self.torch.device('cuda'))
        with self.torch.inference_mode():
            logits = self.model(batch)
        results = []
        for (record, item), record_logits in zip(encoded, logits):
            question = item.questions[0]
            probs = dict(zip(question.option_ids, record_logits[0].float().softmax(-1).tolist()))
            results.append({
                'p_conflict': probs['true'], 'option_probabilities': probs,
                'input_tokens': len(item.input_ids), 'output_tokens': 0,
                'finish_reason': None,
                'prompt_sha256': hashlib.sha256(
                    json.dumps(record, sort_keys=True).encode()).hexdigest(),
            })
        return results
