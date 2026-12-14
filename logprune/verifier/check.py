from __future__ import annotations

import re
from functools import lru_cache
from typing import List, NamedTuple, Optional, Sequence

WILDCARD = '<*>'

_WILDCARD_RE = re.compile(r'<+\s*\*+\s*>')
_BRACE_WILDCARD_RE = re.compile(r'\{[^}]*\*[^}]*\}')


class VerifyResult(NamedTuple):
    ok: bool
    reason: str
    spans: Optional[List[str]] = None


def canon_wildcards(tpl: str, wildcard: str = WILDCARD) -> str:
    t = str(tpl)
    t = _WILDCARD_RE.sub(wildcard, t)
    t = t.replace('<>', wildcard)
    t = _BRACE_WILDCARD_RE.sub(wildcard, t)
    return re.sub(r'\s+', ' ', t).strip()


def match_spans(tpl: str, log: str, wildcard: str = WILDCARD) -> Optional[List[str]]:
    log = str(log)
    frags = str(tpl).split(wildcard)
    if len(frags) == 1:
        return [] if log == frags[0] else None
    if frags[0] and not log.startswith(frags[0]):
        return None
    start = len(frags[0])

    @lru_cache(maxsize=None)
    def find_match(fragment_index: int, position: int):
        if fragment_index == len(frags):
            return () if position == len(log) else None

        fragment = frags[fragment_index]
        if not fragment:
            if fragment_index == len(frags) - 1:
                return (log[position:],) if position < len(log) else None
            if position >= len(log):
                return None
            rest = find_match(fragment_index + 1, position + 1)
            if rest is None:
                return None
            return (log[position:position + 1],) + rest

        if fragment_index == len(frags) - 1:
            candidate = len(log) - len(fragment)
            if candidate <= position or not log.endswith(fragment):
                return None
            rest = find_match(fragment_index + 1, len(log))
            if rest is None:
                return None
            return (log[position:candidate],) + rest

        candidate = log.find(fragment, position + 1)
        while candidate >= 0:
            rest = find_match(
                fragment_index + 1, candidate + len(fragment)
            )
            if rest is not None:
                return (log[position:candidate],) + rest
            candidate = log.find(fragment, candidate + 1)
        return None

    captures = find_match(1, start)
    return list(captures) if captures is not None else None


def literals(tpl: str, wildcard: str = WILDCARD) -> List[str]:
    return [f for f in str(tpl).split(wildcard) if f.strip()]


def source_trace(tpl: str, log: str, wildcard: str = WILDCARD) -> bool:
    log = str(log)
    for frag in literals(tpl, wildcard):
        if frag.strip() not in log:
            return False
    return True


def verify(tpl: str, log: str, wildcard: str = WILDCARD) -> VerifyResult:
    if not tpl:
        return VerifyResult(False, 'empty_template')
    t = canon_wildcards(tpl, wildcard)
    if wildcard not in t:
        if t == str(log):
            return VerifyResult(True, 'constant_template')
        if not source_trace(t, log, wildcard):
            return VerifyResult(False, 'fabricated_literal')
        return VerifyResult(False, 'replay_failed')
    if not source_trace(t, log, wildcard):
        return VerifyResult(False, 'fabricated_literal')
    spans = match_spans(t, log, wildcard)
    if spans is None:
        return VerifyResult(False, 'replay_failed')
    if any(s == '' for s in spans):
        return VerifyResult(False, 'empty_capture')
    return VerifyResult(True, 'ok', spans)


def verify_group(tpl: str, logs: Sequence[str],
                 min_coverage: float = 0.95,
                 wildcard: str = WILDCARD) -> VerifyResult:
    logs = [str(x) for x in logs]
    if not logs:
        return VerifyResult(False, 'no_logs')
    ok = sum(1 for x in logs if verify(tpl, x, wildcard).ok)
    rate = ok / len(logs)
    if rate < min_coverage:
        return VerifyResult(False, 'coverage_%.3f' % rate)
    return VerifyResult(True, 'coverage_%.3f' % rate)
