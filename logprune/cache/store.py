import json
import os
import re
from typing import Dict, List, Optional, Sequence

WILD = '<*>'
_RX = {}


def _key(tpl: str):
    toks = str(tpl).split()
    lits = [t for t in toks if t != WILD]
    return '%d|%s' % (len(lits), lits[0] if lits else '')


def _rx(tpl: str):
    r = _RX.get(tpl)
    if r is None:
        r = re.compile('^' + re.escape(str(tpl)).replace(re.escape(WILD), r'\S+') + '$')
        _RX[tpl] = r
    return r


def coverage(tpl: str, rows: Sequence[str]) -> float:
    r = _rx(tpl)
    return sum(1 for x in rows if r.match(str(x))) / max(len(rows), 1)


class TemplateCache:

    def __init__(self, path: Optional[str] = None, tau: float = 0.9):
        self.path = path
        self.tau = tau
        self.buckets: Dict[str, List[List[str]]] = {}
        if path and os.path.exists(path):
            try:
                self.buckets = json.load(open(path, encoding='utf-8'))
            except Exception:
                self.buckets = {}

    def lookup(self, tpl: str, rows: Sequence[str]) -> Optional[str]:
        bucket = self.buckets.get(_key(tpl), [])

        for src, final in bucket:
            if src == str(tpl):
                return final

        for _src, final in bucket:
            if coverage(final, rows) >= self.tau:
                return final
        return None

    def insert(self, tpl: str, final: str) -> None:
        k = _key(tpl)
        b = self.buckets.setdefault(k, [])
        for src, _f in b:
            if src == tpl:
                return
        b.append([str(tpl), str(final)])

    def save(self) -> None:
        if not self.path:
            return
        json.dump(self.buckets, open(self.path, 'w', encoding='utf-8'),
                  ensure_ascii=False)

    def __len__(self) -> int:
        return sum(len(v) for v in self.buckets.values())
