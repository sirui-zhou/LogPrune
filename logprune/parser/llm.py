from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from typing import Optional, Tuple

BACKENDS = {
    'deepseek': ('https://api.deepseek.com/v1', 'deepseek-chat'),
    'qwen': ('http://127.0.0.1:8000/v1', 'qwen3-8B'),
}

USAGE_LOG = []
CUR_TAG = ['']


def set_tag(name: str) -> None:
    CUR_TAG[0] = str(name)


def dump_usage(path: str) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        for row in USAGE_LOG:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def usage_summary() -> dict:
    agg = {}
    for r in USAGE_LOG:
        k = r.get('tag', '')
        a = agg.setdefault(k, {'calls': 0, 'prompt': 0, 'completion': 0,
                               'reasoning': 0, 'cached': 0, 'seconds': 0.0})
        a['calls'] += 1
        for f in ('prompt', 'completion', 'reasoning', 'cached'):
            a[f] += r.get(f, 0)
        a['seconds'] += r.get('seconds', 0.0)
    return agg
RETRIES = int(os.environ.get('LLM_RETRIES', '3'))


def _credentials(backend: str) -> Tuple[str, str, str]:
    if backend not in BACKENDS:
        raise ValueError('未知后端: %s（可选 %s）' % (backend, list(BACKENDS)))
    base, model = BACKENDS[backend]
    if backend == 'deepseek':
        model = os.environ.get('DEEPSEEK_MODEL', 'deepseek-flash')
    key = (os.environ.get('DEEPSEEK_API_KEY') if backend == 'deepseek'
           else os.environ.get('QWEN_API_KEY', 'dummy'))
    if backend == 'deepseek' and not key:
        raise RuntimeError(
            'DEEPSEEK_API_KEY is required for the DeepSeek backend'
        )
    return base, model, key or ''


def chat(prompt: str, max_tokens: int = 1024, backend: str = 'deepseek',
         temperature: float = 0.0, timeout: int = 900) -> str:
    base, model, key = _credentials(backend)
    if os.environ.get('LLM_BASE_OVERRIDE'):
        base = os.environ['LLM_BASE_OVERRIDE']
        model = os.environ.get('LLM_MODEL_OVERRIDE', model)
        key = os.environ.get('LLM_KEY_OVERRIDE', key)
    payload = {
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': temperature,
        'max_tokens': max_tokens,
    }


    if os.environ.get('DEEPSEEK_THINKING', 'off') == 'off':
        payload['thinking'] = {'type': 'disabled'}
    body = json.dumps(payload).encode('utf-8')
    last: Optional[Exception] = None
    for attempt in range(RETRIES):
        try:
            req = urllib.request.Request(
                base.rstrip('/') + '/chat/completions', data=body,
                headers={'Content-Type': 'application/json',
                         'Authorization': 'Bearer ' + key},
                method='POST')
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            elapsed = time.time() - t0
            u = data.get('usage') or {}
            det = u.get('completion_tokens_details') or {}
            USAGE_LOG.append({
                'tag': CUR_TAG[0],
                'model': model,
                'prompt': u.get('prompt_tokens', 0),
                'completion': u.get('completion_tokens', 0),
                'reasoning': det.get('reasoning_tokens', 0),
                'cached': u.get('prompt_cache_hit_tokens', 0),
                'total': u.get('total_tokens', 0),
                'seconds': round(elapsed, 3),
                'chars': len(prompt),
            })
            return data['choices'][0]['message']['content']


        except (urllib.error.URLError, urllib.error.HTTPError, KeyError,
                json.JSONDecodeError, http.client.HTTPException,
                ConnectionError, TimeoutError) as exc:
            last = exc
            time.sleep(min(2 * (attempt + 1), 30))
    raise RuntimeError('调用后端 %s 失败: %s' % (backend, last))


def available(backend: str = 'qwen', timeout: int = 10) -> bool:
    try:
        base, _ = BACKENDS[backend]
        with urllib.request.urlopen(base.rstrip('/') + '/models', timeout=timeout):
            return True
    except Exception:
        return False
