"""Minimal OpenAI-compatible chat client: SiliconFlow API (default) or a local vLLM server.

Backend is chosen by environment variables (read once, at import):
    LLM_BACKEND   siliconflow (default) | vllm
    LLM_BASE_URL  OpenAI-compatible base URL; default https://api.siliconflow.com/v1 for siliconflow,
                  http://localhost:8000/v1 for vllm (SILICONFLOW_BASE_URL is still honoured)
    VLLM_API_KEY  only if the vLLM server was started with --api-key
The vLLM backend sends Qwen3's thinking switch as chat_template_kwargs (the request field vLLM
understands) instead of SiliconFlow's top-level enable_thinking / thinking_budget.

Calling the client with a list of prompts sends them in parallel through one bounded
thread pool and returns one record per prompt (text, token counts, cost, latency).
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request

BACKEND = os.environ.get('LLM_BACKEND', 'siliconflow').strip().lower()
if BACKEND not in ('siliconflow', 'vllm'):
    raise RuntimeError(f'LLM_BACKEND must be siliconflow or vllm, not {BACKEND!r}')
_DEFAULT_BASE = 'http://localhost:8000/v1' if BACKEND == 'vllm' else 'https://api.siliconflow.com/v1'
API_URL = (os.environ.get('LLM_BASE_URL') or os.environ.get('SILICONFLOW_BASE_URL')
           or _DEFAULT_BASE).rstrip('/') + '/chat/completions'


class ChatAPI:
    """All HTTP requests share one bounded pool (`--max-concurrency`)."""

    def __init__(self, args):
        if BACKEND == 'vllm':
            self.key = os.environ.get('VLLM_API_KEY') or 'EMPTY'
            if args.enable_thinking:
                print('vllm backend: --thinking-budget is not enforced; only max_tokens caps output',
                      flush=True)
        else:
            self.key = os.environ.get('SILICONFLOW_API_KEY')
            if not self.key:
                raise RuntimeError('SILICONFLOW_API_KEY is not set')
        self.args = args
        self.pool = ThreadPoolExecutor(max_workers=args.max_concurrency)

    def complete(self, prompt, stage):
        a = self.args
        body = {'model': a.model, 'messages': [{'role': 'user', 'content': prompt}],
                'temperature': a.temperature, 'max_tokens': a.max_new_tokens,
                'seed': a.seed}
        if BACKEND == 'vllm':     # Qwen3 chat template thinks by default; switch it explicitly
            body['chat_template_kwargs'] = {'enable_thinking': a.enable_thinking}
        else:
            body['enable_thinking'] = a.enable_thinking
            if a.enable_thinking:
                body['thinking_budget'] = a.thinking_budget
        request = urllib.request.Request(
            API_URL, data=json.dumps(body).encode(),
            headers={'Authorization': f'Bearer {self.key}', 'Content-Type': 'application/json'})
        begin = time.monotonic()
        failures = waits = 0
        while True:
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    data = json.loads(response.read())
                break
            except (urllib.error.URLError, TimeoutError) as exc:
                status = getattr(exc, 'code', None)
                # Rate limits (429, RPM/TPM) are never fatal: wait and retry until they pass, so
                # a busy API cannot turn a question into a scored "no answer". Server errors and
                # network failures retry `--retries` times; other HTTP errors fail at once.
                if status != 429:
                    failures += 1
                    if (status is not None and status < 500) or failures >= a.retries:
                        raise RuntimeError(f'{stage}: API error {exc}: '
                                           f'{exc.read().decode() if status else ""}') from exc
                waits += 1
                wait = float(exc.headers.get('Retry-After') or 0) if status else 0
                wait = max(wait, min(60, 2 ** min(waits - 1, 6))) * random.uniform(1, 1.5)
                print(f'{stage}: retry {waits} in {wait:.0f}s after {exc}', flush=True)
                time.sleep(wait)
        choice, usage = data['choices'][0], data.get('usage', {})
        input_tokens = usage.get('prompt_tokens', 0)
        output_tokens = usage.get('completion_tokens', 0)
        return {'stage': stage, 'text': (choice['message'].get('content') or '').strip(),
                'input_tokens': input_tokens, 'output_tokens': output_tokens,
                'reasoning_tokens': (usage.get('completion_tokens_details') or {}).get(
                    'reasoning_tokens', usage.get('reasoning_tokens', 0)),
                'cost_usd': (input_tokens * a.input_price + output_tokens * a.output_price) / 1e6,
                'seconds': time.monotonic() - begin,
                'finish_reason': choice.get('finish_reason'),
                'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()}

    def __call__(self, prompts, stage):
        return list(self.pool.map(lambda p: self.complete(p, stage), prompts))
