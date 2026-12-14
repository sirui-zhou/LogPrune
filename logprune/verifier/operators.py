from __future__ import annotations

import re
from typing import List, Optional, Sequence

from .replay import W, _toks, legal, replay

_KEY_TAIL = re.compile(r'([\w\.\-]+[=:]|<*>)$')


def _fit(tpl: str, rows: Sequence[str]) -> Optional[str]:
    return tpl if legal(tpl, rows) else None


def op_b(tpl: str, rows: Sequence[str]) -> Optional[str]:
    toks = _toks(tpl)
    lens = {len(_toks(r)) for r in rows}
    if len(lens) <= 1:
        return None
    out = []
    p = 0
    while p < len(toks):
        if toks[p] != W:
            p += 1
            continue
        q = p
        while q < len(toks) and toks[q] == W:
            q += 1
        if q - p >= 2:
            out.append(' '.join(toks[:p] + [W] + toks[q:]))
        p = q
    for cand in out:
        if _fit(cand, rows):
            return cand
    return None


def op_c(tpl: str, rows: Sequence[str]) -> Optional[str]:
    toks = _toks(tpl)
    if not toks or toks[-1] == W:
        return None
    if not re.search(r'[=:]$', toks[-1]):
        return None
    for cand in (' '.join(toks[:-1] + [toks[-1] + W]),
                 ' '.join(toks + [W])):
        if _fit(cand, rows):
            return cand
    return None


def op_d(tpl: str, rows: Sequence[str]) -> Optional[str]:
    toks = _toks(tpl)
    for p, t in enumerate(toks):
        if t == W or not re.search(r'[=:]$', t):
            continue
        if p + 1 < len(toks) and toks[p + 1] == W:
            continue
        new = list(toks)
        new[p] = t + W
        cand = ' '.join(new)
        if _fit(cand, rows):
            return cand
    return None


OPS = {'B': op_b, 'C': op_c, 'D': op_d}


def apply_ops(tpl: str, rows: Sequence[str], enable: str) -> str:
    cur = tpl
    for name in ('B', 'C', 'D'):
        if name not in enable:
            continue
        fn = OPS[name]
        nxt = fn(cur, rows)
        if nxt and nxt != cur:
            cur = nxt
    return cur
