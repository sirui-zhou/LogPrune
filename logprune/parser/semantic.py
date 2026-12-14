from __future__ import annotations

import os
import types
from typing import List, Sequence, Union

import torch




try:
    import torch.distributed.tensor
except Exception:
    pass
if hasattr(torch, 'distributed') and not hasattr(torch.distributed, 'tensor'):
    _shim = types.ModuleType('torch.distributed.tensor')

    class _DTensor:
        pass

    _shim.DTensor = _DTensor
    torch.distributed.tensor = _shim

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BASE = os.path.join(W, '_archive', 'models', 'flan-t5-base')
DEFAULT_ADAPTER = os.path.join(W, 'validator_lora', 'out3', 'checkpoint-636')




TAU = float(os.environ.get('VRPARSER_GATE_TAU', '0.5'))

PH = '[VAR]'
PROMPT = ('Log: {log}\nTemplate: {tpl}\n'
          'Is this template a correct abstraction of the log? Answer yes or no.')
MAX_LEN = 320

_CACHE = {}


def _load(base: str, adapter: str):
    key = (base, adapter)
    if key in _CACHE:
        return _CACHE[key]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSeq2SeqLM.from_pretrained(base)
    if adapter and os.path.isdir(adapter):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.to(dev).eval()
    yes_id = tok('yes', add_special_tokens=False).input_ids[0]
    no_id = tok('no', add_special_tokens=False).input_ids[0]
    _CACHE[key] = (tok, model, dev, yes_id, no_id)
    return _CACHE[key]


@torch.no_grad()
def _score_batch(tok, model, dev, yes_id, no_id, texts, bs=16) -> List[float]:
    out: List[float] = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], return_tensors='pt', truncation=True,
                max_length=MAX_LEN, padding=True).to(dev)
        dec = torch.full((b['input_ids'].shape[0], 1), model.config.pad_token_id,
                         dtype=torch.long, device=dev)
        logits = model(input_ids=b['input_ids'], attention_mask=b['attention_mask'],
                       decoder_input_ids=dec).logits[:, 0]
        p = torch.softmax(torch.stack([logits[:, yes_id], logits[:, no_id]], dim=1),
                          dim=1)[:, 0]
        out.extend(p.float().cpu().tolist())
    return out


def score(logs: Union[str, Sequence[str]], tpls: Union[str, Sequence[str]],
          base: str = DEFAULT_BASE, adapter: str = DEFAULT_ADAPTER,
          bs: int = 16):
    single = isinstance(logs, str)
    if single:
        logs, tpls = [logs], [tpls]
    texts = [PROMPT.format(log=str(l)[:500], tpl=str(t).replace('<*>', PH)[:300])
             for l, t in zip(logs, tpls)]
    tok, model, dev, yes_id, no_id = _load(base, adapter)
    ps = _score_batch(tok, model, dev, yes_id, no_id, texts, bs)
    return ps[0] if single else ps


def admits(log: str, new_tpl: str, old_tpl: str, tau: float = TAU,
           base: str = DEFAULT_BASE, adapter: str = DEFAULT_ADAPTER):
    if str(new_tpl) == str(old_tpl):
        return True, 1.0, 'Unchanged'
    s = score(log, new_tpl, base=base, adapter=adapter)
    if s > tau:
        return True, s, 'Accepted'
    return False, s, 'C5_semantic'


if __name__ == '__main__':
    good_log = 'Progress of TaskAttempt attempt_1445_0005_m_000008_1 is : 0.4'
    good = 'Progress of TaskAttempt <*> is : <*>'
    bad = 'Progress of TaskAttempt attempt_<*>_<*>_m_<*>_<*> is : <*>'
    sg = score(good_log, good)
    sb = score(good_log, bad)
    print('  正确的模板 P(yes) = %.3f  → %s' % (sg, '放行' if sg > TAU else '打回'))
    print('  Qwen 式欠掩 P(yes) = %.3f  → %s' % (sb, '放行' if sb > TAU else '打回'))
    print('  间隔 = %.3f（<0.1 说明这个 adapter 不适合这份数据）' % (sg - sb))
