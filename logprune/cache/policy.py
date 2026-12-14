from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

from logprune.verifier.check import canon_wildcards, literals, verify

WHY_EMPTY = 'empty_template'
WHY_EMPTY_ROWS = 'empty_group'
WHY_ALL_OK = 'all_rows_replayed'
WHY_PARTIAL = 'partial_group_coverage'
WHY_NONE = 'no_row_replayed'
WHY_SOURCE = 'literal_not_in_source'


def literals_from_rows(tpl: str, rows: Sequence[str]) -> bool:
    import os
    import re
    lits = [l for l in literals(tpl) if l.strip()]
    if not lits:
        return True
    rows = [str(r) for r in rows]
    if os.environ.get('R1_STEM') == '1':
        stem = lambda x: re.sub(r'[^0-9A-Za-z]', '', x)
        srows = [stem(r) for r in rows]
        return all(any(stem(l) in r for r in srows) for l in lits)
    return all(any(l in r for r in rows) for l in lits)


@dataclass
class Decision:
    action: str
    template: str
    reason: str
    failed_rows: List[int] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.action == 'ACCEPT'


def soft_warnings(tpl: str, rows: Sequence[str]) -> List[str]:
    warn: List[str] = []
    tokens = tpl.split()
    if tokens and all(t == '<*>' for t in tokens):
        warn.append('all_tokens_masked')
    if tokens and len(tokens) == 1:
        warn.append('single_token_template')

    if len(rows) >= 2 and tokens:
        row_tokens = [str(r).split() for r in rows]
        if all(len(r) == len(tokens) for r in row_tokens):
            for pos, token in enumerate(tokens):
                if token != '<*>':
                    continue
                values = {r[pos] for r in row_tokens}
                if len(values) == 1:
                    warn.append('constant_position_masked:%d' % pos)
    return warn


def check_candidate(candidate: str, rows: Sequence[str]) -> Decision:
    tpl = canon_wildcards(str(candidate).strip())


    if not tpl:
        return Decision('REPAIR', tpl, WHY_EMPTY)
    if not rows:
        return Decision('REPAIR', tpl, WHY_EMPTY_ROWS)


    if not literals_from_rows(tpl, rows):
        return Decision('REPAIR', tpl, WHY_SOURCE)


    failed = [i for i, row in enumerate(rows) if not verify(tpl, str(row)).ok]


    if not failed:
        return Decision('ACCEPT', tpl, WHY_ALL_OK,
                        warnings=soft_warnings(tpl, rows))
    if len(failed) < len(rows):
        return Decision('SPLIT', tpl, WHY_PARTIAL, failed_rows=failed)
    return Decision('REPAIR', tpl, WHY_NONE, failed_rows=failed)


def split_rows(decision: Decision, rows: Sequence[str]):
    bad = set(decision.failed_rows)
    good = [i for i in range(len(rows)) if i not in bad]
    return good, list(decision.failed_rows)
