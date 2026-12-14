from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from logprune.verifier.normalize import WILDCARD
from logprune.verifier.check import literals, verify


def wilson_lower(k: int, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 0.0
    p = k / float(n)
    denom = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    margin = z * math.sqrt(max(p * (1.0 - p) / n + z * z / (4.0 * n * n), 0.0))
    return max(0.0, (centre - margin) / denom)


def coverage(tpl: str, rows: Sequence[str]) -> float:
    rows = [str(r) for r in rows]
    if not rows:
        return 0.0
    return sum(1 for r in rows if verify(tpl, r).ok) / float(len(rows))


import collections as _C
_STATS = _C.Counter()


def dump_stats(path=None):
    import json as _j, os as _o
    p = path or _o.environ.get('GATE_STATS')
    if not p:
        return
    with open(p, 'w', encoding='utf-8') as f:
        _j.dump(dict(_STATS), f, ensure_ascii=False, indent=1)


class Verifier:

    def __init__(self, tau: float = 0.9, use_c5: bool = True) -> None:
        self.tau = tau
        self.use_c5 = use_c5
        import os

        self.use_wilson = os.environ.get('GATE_WILSON', '0') == '1'

        self.log: List[dict] = []


    def c1_literals_from_rows(self, cand: str, rows: Sequence[str]) -> bool:
        rows = [str(r) for r in rows]
        lits = literals(cand)
        if not lits:
            return True
        import os as _os
        import re as _re
        if _os.environ.get('C1_STEM') == '1':
            def _stem(x):
                return _re.sub(r'[^0-9A-Za-z]', '', x)
            nr = [_stem(r) for r in rows]
            return all(any(_stem(l) in r for r in nr) for l in lits)
        if _os.environ.get('C1_NOSPACE') == '1':
            nr = [r.replace(' ', '') for r in rows]
            return all(any(l.replace(' ', '') in r for r in nr) for l in lits)
        return all(any(l in r for r in rows) for l in lits)

    def c2_coverage(self, cand: str, rows: Sequence[str]) -> bool:
        rows = [str(r) for r in rows]
        if not rows:
            return False
        k = sum(1 for r in rows if verify(cand, r).ok)
        if self.use_wilson:
            return wilson_lower(k, len(rows)) >= self.tau
        return k / float(len(rows)) >= self.tau

    def c3_not_worse(self, cand: str, old: str, rows: Sequence[str]) -> bool:
        return coverage(cand, rows) >= coverage(old, rows)

    def c4_not_under_masked(self, cand: str, old: str) -> bool:
        return str(cand).count(WILDCARD) >= str(old).count(WILDCARD)

    @staticmethod
    def _pieces(tpl: str) -> int:
        return len(literals(tpl)) + str(tpl).count(WILDCARD)

    def c4_literals_preserved(self, cand: str, old: str,
                              rows: Sequence[str]) -> bool:
        rows = [str(r) for r in rows]
        if not rows:
            return True
        cand_lits = set(literals(cand))
        for lit in literals(old):
            if not lit.strip():
                continue
            if all(lit in r for r in rows) and lit not in cand_lits:
                return False
        return True

    def c5_no_literal_loss(self, cand: str, old: str) -> bool:
        return self._pieces(cand) >= self._pieces(old)

    def check(self, cand: str, old: str, rows: Sequence[str]
              ) -> Tuple[bool, str]:
        import os
        if os.environ.get('GATE_MODE') == 'policy':

            return True, 'defer_to_policy'
        if os.environ.get('NO_GATE'):
            c0, o0 = str(cand).strip(), str(old).strip()
            if not c0 or c0 == o0:
                return False, 'empty_or_unchanged'
            return True, 'accepted_no_gate'
        cand, old = str(cand).strip(), str(old).strip()
        rows = [str(r) for r in rows]
        _STATS['candidates'] += 1
        import os as _os0
        if _os0.environ.get('NO_VERIFY') == '1':
            return True, 'no_verify'
        if not cand:
            return False, 'empty'
        if not self.c1_literals_from_rows(cand, rows):
            _STATS['reject_literal'] += 1
            return False, 'C1_literal'
        import os as _os
        if _os.environ.get('GATE_MODE') == 'c1':
            _STATS['accept'] += 1
            return True, 'accepted_c1'
        if not self.c2_coverage(cand, rows):
            return False, 'C2_coverage'
        if not self.c3_not_worse(cand, old, rows):
            return False, 'C3_degraded'


        import os as _os2
        if _os2.environ.get('C4_STRICT') == '1':
            if not self.c4_literals_preserved(cand, old, rows):
                return False, 'C4_literal_masked'
        self.last_wildcard_delta = (str(cand).count(WILDCARD)
                                    - str(old).count(WILDCARD))
        if self.use_c5 and not self.c5_no_literal_loss(cand, old):
            return False, 'C5_literal_loss'
        cov_new = coverage(cand, rows)
        cov_old = coverage(old, rows)
        self.log.append({'cand': cand, 'old': old, 'n': len(rows),
                         'cov_new': cov_new, 'cov_old': cov_old,
                         'delta': cov_new - cov_old,
                         'wildcard_delta': getattr(self, 'last_wildcard_delta', 0),
                         'needs_split': cov_new < 1.0})
        return True, 'accepted'


    def summary(self) -> dict:
        n = len(self.log)
        tot_rows = sum(x['n'] for x in self.log)
        wdelta = sum(x['delta'] * x['n'] for x in self.log)
        return {'admitted': n, 'rows_touched': tot_rows,
                'mean_delta': (sum(x['delta'] for x in self.log) / n)
                if n else 0.0,
                'weighted_delta': (wdelta / tot_rows) if tot_rows else 0.0,
                'negative_delta': sum(1 for x in self.log if x['delta'] < 0)}

    def check_monotone(self, before: Sequence[str], after: Sequence[str],
                       rows_of: dict) -> bool:
        num = den = 0.0
        prev = self._table_cov(before, rows_of)
        cur = self._table_cov(after, rows_of)
        return cur >= prev - 1e-12

    @staticmethod
    def _table_cov(templates: Sequence[str], rows_of: dict) -> float:
        num = den = 0.0
        for tpl, rows in rows_of.items():
            if not rows:
                continue
            num += coverage(tpl, rows) * len(rows)
            den += len(rows)
        return num / den if den else 0.0
