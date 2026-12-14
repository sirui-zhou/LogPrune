from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable, List, Optional, Sequence

W = '<*>'
MAX_SPAN = 12
_PREFILTER = 120


def _toks(t: str) -> List[str]:
    return str(t).split()


def replay(tpl_tokens: Sequence[str], log_tokens: Sequence[str],
           max_span: int = MAX_SPAN) -> bool:
    n, m = len(tpl_tokens), len(log_tokens)

    @lru_cache(maxsize=None)
    def dp(i: int, j: int) -> bool:
        if i == n:
            return j == m
        tok = tpl_tokens[i]
        if tok != W:
            if W in tok:
                pat = '^' + re.escape(tok).replace(re.escape(W), '.*') + '$'
                return (j < m and re.match(pat, log_tokens[j]) is not None
                        and dp(i + 1, j + 1))
            return j < m and tok == log_tokens[j] and dp(i + 1, j + 1)
        upper = min(m, j + max_span)
        for end in range(j + 1, upper + 1):
            if dp(i + 1, end):
                return True
        return False

    return dp(0, 0)


def legal(tpl: str, rows: Sequence[str]) -> bool:
    tt = _toks(tpl)
    rows = [str(r) for r in rows]
    if not tt or not rows:
        return False
    probe = rows[:_PREFILTER]
    for r in probe:
        if not replay(tt, _toks(r)):
            return False
    for r in rows[_PREFILTER:]:
        if not replay(tt, _toks(r)):
            return False
    return True


def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[m]




def _p1_format(toks: List[str]) -> str:
    out: List[str] = []
    for t in toks:
        if t == W and out and out[-1] == W:
            continue
        out.append(t)
    return ' '.join(out)


def _p3_affix(toks: List[str], rows: Sequence[str]) -> Iterable[str]:
    rts = [_toks(r) for r in rows[:200]]
    if not rts:
        return
    for p, t in enumerate(toks):
        if t != W:
            continue
        heads, tails, ok = set(), set(), True
        for x in rts:

            if len(x) != len(toks):
                ok = False
                break
            v = x[p]
            h = re.match(r'^([^\w\s]{1,3})', v)
            tl = re.search(r'([^\w\s]{1,3})$', v)
            heads.add(h.group(1) if h else '')
            tails.add(tl.group(1) if tl else '')
        if not ok or len(heads) != 1 or len(tails) != 1:
            continue
        h, tl = heads.pop(), tails.pop()
        if not h and not tl:
            continue
        new = list(toks)
        new[p] = h + W + tl
        yield ' '.join(new)


def _p4_ident(toks: List[str], rows: Sequence[str]) -> Iterable[str]:
    for p in range(len(toks) - 1):
        if toks[p] == W or toks[p + 1] != W:
            continue
        lit = toks[p]
        pat = re.compile(r'^' + re.escape(lit) + r'\S+$')
        good = 0
        for r in rows[:200]:
            for v in _toks(r):
                if pat.match(v):
                    good += 1
                    break
        if good >= min(len(rows), 200) * 0.9:
            yield ' '.join(toks[:p] + [lit + W] + toks[p + 2:])


def candidates(p0: str, rows: Sequence[str]) -> List[str]:
    toks = _toks(p0)
    out = [_p1_format(toks)]
    for gen in (_p3_affix, _p4_ident):
        out += list(gen(toks, rows))
    seen, uniq = set(), []
    for c in out:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def adopt(p0: str, rows: Sequence[str]) -> str:
    p0 = ' '.join(_toks(p0))
    if legal(p0, rows):
        return p0
    base = _toks(p0)
    best: Optional[str] = None
    best_d = 10 ** 9
    for cand in candidates(p0, rows):
        if cand == p0:
            continue
        if not legal(cand, rows):
            continue
        d = edit_distance(base, _toks(cand))
        if d < best_d:
            best, best_d = cand, d
    return best if best is not None else p0
