from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence

WILDCARD = '<*>'


def _split_positions(toks: List[List[str]]) -> Optional[List[List[int]]]:
    L = len(toks[0])
    if L < 2 or len(toks) < 20:
        return None
    if any(len(t) != L for t in toks):
        return None
    word_split = os.environ.get('WORD_SPLIT') == '1'
    if os.environ.get('NO_SPLIT') == '1':
        return None
    for pos in range(L):
        vals = Counter(t[pos] for t in toks)
        if not (2 <= len(vals) <= 6):
            continue
        if word_split:
            words = all(re.fullmatch(r'[A-Za-z][A-Za-z_-]*', v) for v in vals)
            if words:
                groups = defaultdict(list)
                for i, t in enumerate(toks):
                    groups[t[pos]].append(i)
                if len(groups) >= 2 and min(len(g) for g in groups.values()) >= 5:
                    return list(groups.values())
                continue
        if os.environ.get('ONLY_WORD') == '1':
            continue
        top, cnt = vals.most_common(1)[0]
        if cnt / len(toks) < float(os.environ.get('SPLIT_MIN_SHARE', '0.9')):
            continue
        minority = [v for v in vals if v != top]
        if any((re.fullmatch(r'[0-9]+', v) or len(v) > 16) for v in minority):
            continue
        groups = defaultdict(list)
        for i, t in enumerate(toks):
            groups[t[pos]].append(i)
        if all(len(g) >= 2 for g in groups.values()):
            return list(groups.values())
    return None


def rebuild_template(rows: Sequence[str], rex: Sequence[str]) -> Optional[str]:
    masked = []
    for r in rows:
        x = str(r)
        for rx in rex:
            x = re.sub(rx, WILDCARD, x)
        masked.append(x.split())
    L = len(masked[0])
    if any(len(t) != L for t in masked):
        return None
    out = []
    for i in range(L):
        vals = {t[i] for t in masked}
        out.append(vals.pop() if len(vals) == 1 else WILDCARD)
    return ' '.join(out)


def split_and_rebuild(clusters, msgs: Sequence[str],
                      rex: Sequence[str]
                      ) -> tuple:
    row_tpl = [None] * len(msgs)
    n_split = 0
    n_sub = 0
    for _cid, cobj in clusters.items():
        idxs = list(cobj.row_ids)
        rows = [msgs[i] for i in idxs]
        toks = [r.split() for r in rows]
        parts = _split_positions(toks) if len(idxs) >= 20 else None
        if parts is None:
            tpl = rebuild_template(rows, rex)
            if tpl is None and os.environ.get('SPLIT_LEN') == '1':

                by_len = {}
                for k, r in enumerate(rows):
                    by_len.setdefault(len(r.split()), []).append(k)
                for _L, sub in by_len.items():
                    sub_idx = [idxs[k] for k in sub]
                    t2 = rebuild_template([msgs[i] for i in sub_idx], rex)
                    if t2 is None:
                        t2 = msgs[sub_idx[0]]
                    for i in sub_idx:
                        row_tpl[i] = t2
                n_split += 1
                n_sub += len(by_len)
                continue
            if tpl is None:
                tpl = rows[0]
            for i in idxs:
                row_tpl[i] = tpl
            n_sub += 1
            continue
        n_split += 1
        for part in parts:
            sub_idx = [idxs[k] for k in part]
            tpl = rebuild_template([msgs[i] for i in sub_idx], rex)
            if tpl is None:
                tpl = msgs[sub_idx[0]]
            for i in sub_idx:
                row_tpl[i] = tpl
        n_sub += len(parts)
    return row_tpl, n_split, n_sub
