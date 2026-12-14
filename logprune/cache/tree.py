import json
import os
import re
from typing import Dict, List, Optional, Sequence

WILD = '<*>'
_RX = {}


def _rx(tpl: str):
    r = _RX.get(tpl)
    if r is None:
        r = re.compile('^' + re.escape(str(tpl)).replace(re.escape(WILD), r'\S+') + '$')
        _RX[tpl] = r
    return r


def coverage(tpl: str, rows: Sequence[str]) -> float:
    r = _rx(tpl)
    return sum(1 for x in rows if r.match(str(x))) / max(len(rows), 1)


def _lits(tpl: str) -> List[str]:
    return [t for t in str(tpl).split() if t != WILD]


class Node:
    __slots__ = ('children', 'entries')

    def __init__(self):
        self.children: Dict[str, 'Node'] = {}
        self.entries: List[List[str]] = []


class TemplateTree:

    def __init__(self, path: Optional[str] = None, tau: float = 0.9):
        self.path = path
        self.tau = tau
        self.root = Node()
        self.size = 0
        self._reload()


    def _reload(self) -> None:
        if not (self.path and os.path.exists(self.path)):
            return
        try:
            data = json.load(open(self.path, encoding='utf-8'))
        except Exception:
            return
        for src, fin in data:
            self.insert(src, fin)

    def save(self) -> None:
        if not self.path:
            return
        rows = []

        def dfs(n):
            rows.extend(n.entries)
            for ch in n.children.values():
                dfs(ch)

        dfs(self.root)
        json.dump(rows, open(self.path, 'w', encoding='utf-8'),
                  ensure_ascii=False)


    def insert(self, tpl: str, final: str) -> None:
        node = self.root
        for t in _lits(tpl):
            node = node.children.setdefault(t, Node())
        for src, _f in node.entries:
            if src == str(tpl):
                return
        node.entries.append([str(tpl), str(final)])
        self.size += 1

    def _collect(self, node: Node, out: List[List[str]], limit: int = 400) -> None:
        out.extend(node.entries)
        for ch in node.children.values():
            if len(out) >= limit:
                return
            self._collect(ch, out, limit)

    def lookup(self, tpl: str, rows: Sequence[str]) -> Optional[str]:
        node = self.root
        for t in _lits(tpl):
            nxt = node.children.get(t)
            if nxt is None:
                break
            node = nxt
        cands: List[List[str]] = []
        self._collect(node, cands)
        for src, fin in cands:
            if src == str(tpl):
                return fin
        for _src, fin in cands:
            if coverage(fin, rows) >= self.tau:
                return fin
        return None

    def __len__(self) -> int:
        return self.size
