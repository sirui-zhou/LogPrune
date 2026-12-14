from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

from logprune.verifier.normalize import WILDCARD, legacy_post, restore_affix
from logprune.parser.revise import coverage

IDENT_WILD = re.compile(r'^([A-Za-z][A-Za-z0-9_]*)-' + re.escape(WILDCARD) + r'$')


def merge_ident_wildcard(tpl: str, rows: Sequence[str],
                         wildcard: str = WILDCARD) -> str:
    toks = str(tpl).split()
    aligned = [str(r).split() for r in rows
               if len(str(r).split()) == len(toks)]
    if not aligned:
        return tpl
    out = list(toks)
    changed = False
    for i, tok in enumerate(toks):
        m = IDENT_WILD.match(str(tok))
        if not m:
            continue
        pre = m.group(1) + '-'
        if all(r[i].startswith(pre) and r[i][len(pre):].isdigit()
               for r in aligned):
            out[i] = wildcard
            changed = True
    return ' '.join(out) if changed else tpl


def collapse_wildcards(tpl: str) -> str:
    out: List[str] = []
    for t in str(tpl).split():
        if t == WILDCARD and out and out[-1] == WILDCARD:
            continue
        out.append(t)
    return ' '.join(out)


def trim_edge_wildcards(tpl: str) -> str:
    toks = str(tpl).split()
    while len(toks) > 1 and toks[0] == WILDCARD:
        toks.pop(0)
    while len(toks) > 1 and toks[-1] == WILDCARD:
        toks.pop()
    return ' '.join(toks)


def apply_one(tpl: str, rows: Sequence[str], ops: Dict[str, bool],
              wildcard: str = WILDCARD) -> str:
    rows = [str(r) for r in rows]
    base_cov = coverage(tpl, rows)
    cur = str(tpl)


    if ops.get('ident_merge', True):
        nxt = merge_ident_wildcard(cur, rows, wildcard)
        if nxt and nxt != cur:
            cur = nxt

    if ops.get('collapse'):
        nxt = collapse_wildcards(cur)
        if nxt and coverage(nxt, rows) >= base_cov:
            cur = nxt

    if ops.get('affix'):
        nxt = restore_affix(cur, rows, wildcard)
        if nxt and coverage(nxt, rows) >= base_cov:
            cur = nxt

    if ops.get('edges'):
        nxt = trim_edge_wildcards(cur)
        if nxt and coverage(nxt, rows) >= base_cov:
            cur = nxt

    if ops.get('legacy'):
        try:
            nxt = legacy_post([cur])[0]
            if nxt and coverage(nxt, rows) >= base_cov:
                cur = nxt
        except Exception:
            pass

    return cur


def run(templates: Sequence[str], rows_of: Dict[str, List[str]],
        ops: Optional[Dict[str, bool]] = None) -> List[str]:
    ops = ops or {'collapse': True, 'affix': True, 'edges': False,
                  'legacy': True}
    cache: Dict[str, str] = {}
    out: List[str] = []
    for t in templates:
        t = str(t)
        if t not in cache:
            cache[t] = apply_one(t, rows_of.get(t, []), ops)
        out.append(cache[t])
    return out
