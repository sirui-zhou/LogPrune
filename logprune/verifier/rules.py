import re
from typing import Dict, List, Optional, Sequence, Set

WILD = '<*>'
BAD_TEXT = re.compile(r'(template\s*:|corrected\s*:|^\s*[-*]\s|<\|)', re.I)


def toks(tpl: str) -> List[str]:
    return str(tpl).split()


def lits(tpl: str) -> List[str]:
    return [x for x in str(tpl).replace(WILD, '\x00').split('\x00') if x.strip()]



def c0_complete(cand: str) -> bool:
    c = str(cand).strip()
    if not c:
        return False
    if '\n' in c or BAD_TEXT.search(c):
        return False
    if '*' in c.replace(WILD, ''):
        return False
    return len(toks(c)) > 0



def c1_provenance(cand: str, rows: Sequence[str]) -> bool:
    return all(any(l in r for r in rows) for l in lits(cand))



_RX_CACHE: Dict[str, 're.Pattern'] = {}


def _rx(tpl: str):
    r = _RX_CACHE.get(tpl)
    if r is None:
        r = re.compile('^' + re.escape(tpl).replace(re.escape(WILD), r'\S+') + '$')
        _RX_CACHE[tpl] = r
    return r


def c2_realizable(cand: str, rows: Sequence[str]) -> bool:
    rx = _rx(str(cand))
    return any(rx.match(str(r)) for r in rows)



def c3_new_literals(base: str, cand: str, rows: Sequence[str]) -> bool:
    b, c = toks(base), toks(cand)
    if len(b) != len(c):
        return True
    for i, (x, y) in enumerate(zip(b, c)):
        if x == WILD and y != WILD:
            for r in rows:
                rt = toks(r)
                if i < len(rt) and rt[i] != y:
                    return False
    return True



def c4_token_boundary(cand: str, rows: Sequence[str]) -> bool:
    vocab: Set[str] = set()
    for r in rows:
        vocab.update(toks(r))
    for t in toks(cand):
        if t == WILD:
            continue
        if ' ' in t or t not in vocab:
            return False
    return True



def c5_degeneracy(base: str, cand: str) -> bool:
    bt, ct = toks(base), toks(cand)
    if not ct:
        return False
    if any(t != WILD for t in bt) and all(t == WILD for t in ct):
        return False
    return True


ORDER = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5']


def first_failure(base: str, cand: str, rows: Sequence[str],
                  enabled: Sequence[str] = ('C0', 'C1')) -> str:
    cand = str(cand)
    if 'C0' in enabled and not c0_complete(cand):
        return 'C0'
    if 'C1' in enabled and not c1_provenance(cand, rows):
        return 'C1'
    if 'C2' in enabled and not c2_realizable(cand, rows):
        return 'C2'
    if 'C3' in enabled and not c3_new_literals(base, cand, rows):
        return 'C3'
    if 'C4' in enabled and not c4_token_boundary(cand, rows):
        return 'C4'
    if 'C5' in enabled and not c5_degeneracy(base, cand):
        return 'C5'
    return 'PASS'
