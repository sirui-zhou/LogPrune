from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

from . import llm
from logprune.verifier.normalize import WILDCARD
from logprune.verifier.check import literals, verify





_GATE_ON = os.environ.get('VRPARSER_GATE', '0') == '1'

PROMPT = '\n'.join([
    'Below are {n} log messages and the template an automatic parser produced for each.',
    'Some templates are WRONG: they may mask symbols that should stay, or keep values '
    'that should be masked.',
    '',
    'Fix each template so that:',
    '- every value that changes between messages of the same event becomes <*>',
    '- every word or symbol that is part of the fixed message stays exactly as written',
    '- the template must still match the given message',
    '',
    'Output exactly {n} lines in the form "N: corrected template". No other text.',
    '',
    '{items}',
])

_ITEM = '%d.\n   message  : %s\n   template : %s'
_NUMBERED = re.compile(r'\s*(\d+)\s*[:.)]\s*(.+)$')


def parse_numbered(text: str, n: int) -> Dict[int, str]:
    got: Dict[int, str] = {}
    for line in text.split('\n'):
        m = _NUMBERED.match(line)
        if not m:
            continue
        idx = int(m.group(1)) - 1
        if 0 <= idx < n and idx not in got:
            got[idx] = m.group(2).strip()
    return got


def coverage(tpl: str, rows: Sequence[str]) -> float:
    rows = [str(x) for x in rows]
    if not rows:
        return 0.0
    return sum(1 for x in rows if verify(tpl, x).ok) / len(rows)


def wildcards(tpl: str) -> int:
    return str(tpl).count(WILDCARD)


_REASON = {'C1_literal': 'C1_fabricated', 'C3_degraded': 'C3_regression',
           'C4_under_masked': 'C4_undermask', 'accepted': 'ok'}


def admit(new: str, old: str, rows: Sequence[str],
          tau: float = 0.9) -> Tuple[bool, str]:
    import os as _os
    if _os.environ.get('GATE_OFF') == '1':
        return True, 'gate_off'
    if _os.environ.get('GATE_MODE') == 'policy':

        return True, 'defer_to_policy'
    from logprune.parser.gate import Verifier
    ok, why = Verifier(tau).check(new, old, rows)
    return ok, _REASON.get(why, why)


def verify_proposal(raw_log: str, old_tmpl: str, new_tmpl: str,
                    group_logs: Optional[Sequence[str]] = None,
                    tau: float = 0.9) -> Tuple[bool, str]:
    if not 0.0 <= tau <= 1.0:
        raise ValueError('tau must be between 0 and 1')

    if str(new_tmpl) == str(old_tmpl):
        return True, 'Unchanged'

    rows = [str(row) for row in group_logs] if group_logs is not None else []
    raw_log = str(raw_log)
    if raw_log not in rows:
        rows.insert(0, raw_log)

    ok, reason = admit(str(new_tmpl), str(old_tmpl), rows, tau)
    if ok:
        return True, 'Accepted'
    return False, reason


def repair(groups: Dict[str, List[int]], messages: Sequence[str],
           backend: str = 'deepseek', top_n: int = 50, tau: float = 0.9,
           return_trace: bool = False):
    ordered = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:top_n]
    trace: List[dict] = []
    if not ordered:
        return ({}, trace) if return_trace else {}

    items = '\n'.join(
        _ITEM % (i + 1, str(messages[idx[0]])[:220], tpl[:220])
        for i, (tpl, idx) in enumerate(ordered))
    text = llm.chat(PROMPT.format(n=len(ordered), items=items),
                    max_tokens=64 * len(ordered), backend=backend)
    parsed = parse_numbered(text, len(ordered))

    out: Dict[str, str] = {}
    for i, (tpl, idx) in enumerate(ordered):
        cand = parsed.get(i)
        if not cand or cand == tpl:
            continue
        rows = [messages[j] for j in idx]
        ok, reason = admit(cand, tpl, rows, tau)
        gate_s = None
        if ok and _GATE_ON:

            from .semantic import admits as _gate, TAU as _GATE_TAU
            g_ok, gate_s, g_reason = _gate(messages[idx[0]], cand, tpl, tau=_GATE_TAU)
            if not g_ok:
                ok, reason = False, g_reason
        trace.append({
            'old': tpl, 'new': cand, 'rows': len(rows),
            'admitted': ok, 'reason': reason, 'gate_score': gate_s,
            'fabricated': reason == 'C1_fabricated',
        })
        if ok:
            out[tpl] = cand.replace(WILDCARD + WILDCARD, WILDCARD)
    return (out, trace) if return_trace else out


def repair_apply(templates: Sequence[str], mapping: Dict[str, str]) -> List[str]:
    return [mapping.get(str(t), str(t)) for t in templates]


def group_by_template(templates: Sequence[str]) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {}
    for i, tpl in enumerate(templates):
        groups.setdefault(str(tpl), []).append(i)
    return groups


def select_budgeted_groups(groups: Dict[str, List[int]],
                           messages: Sequence[str],
                           max_items: int = 80,
                           max_prompt_chars: int = 24000,
                           message_chars: int = 160,
                           template_chars: int = 160,
                           item_template: str = _ITEM,
                           prompt_template: str = PROMPT
                           ) -> List[Tuple[str, List[int]]]:
    if max_items < 0:
        raise ValueError('max_items must be non-negative')
    if max_prompt_chars < 0:
        raise ValueError('max_prompt_chars must be non-negative')
    if message_chars < 0 or template_chars < 0:
        raise ValueError('item character limits must be non-negative')
    if max_items == 0 or not groups:
        return []

    candidates = []
    for template, indices in groups.items():
        if not indices:
            continue
        message = str(messages[indices[0]])[:message_chars]
        item = item_template % (1, message, str(template)[:template_chars])
        density = len(indices) / max(len(item), 1)
        candidates.append((density, len(indices), str(template), list(indices)))
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))

    selected: List[Tuple[str, List[int]]] = []
    for _density, _rows, template, indices in candidates:
        if len(selected) >= max_items:
            break
        trial = selected + [(template, indices)]
        items = '\n'.join(
            item_template % (i + 1,
                             str(messages[group_indices[0]])[:message_chars],
                             group_template[:template_chars])
            for i, (group_template, group_indices) in enumerate(trial)
        )
        prompt = prompt_template.format(n=len(trial), items=items)
        if len(prompt) <= max_prompt_chars:
            selected = trial
    return selected











def replay_all(template: str, rows: Sequence[str]) -> bool:
    rows = [str(r) for r in rows]
    if not rows:
        return False
    return all(verify(template, r).ok for r in rows)


def literals_everywhere(template: str, rows: Sequence[str]) -> bool:
    rows = [str(r) for r in rows]
    lits = literals(template)
    if not lits:
        return True
    return all(x in r for x in lits for r in rows)


def admit_strict(cand: str, old: str, rows: Sequence[str],
                 tau: float = 0.9) -> Tuple[bool, str]:
    cand = str(cand).strip()
    old = str(old).strip()
    rows = [str(r) for r in rows]
    if not cand or cand == old:
        return False, 'unchanged'
    if not literals_everywhere(cand, rows):
        return False, 'S1_fabricated_literal'
    if not replay_all(cand, rows):
        return False, 'S2_replay_failed'
    if cand.count(WILDCARD) < old.count(WILDCARD):
        return False, 'S3_undermasked'
    return True, 'accepted'


def merge_candidate(old_tpl: str, line: str) -> Optional[str]:
    a = str(old_tpl).split()
    b = str(line).split()
    if not a or not b:
        return None

    from difflib import SequenceMatcher
    sm = SequenceMatcher(None, a, b, autojunk=False)
    out: List[str] = []
    for tag, i1, i2, _j1, _j2 in sm.get_opcodes():
        if tag == 'equal':
            out.extend(a[i1:i2])
        else:
            if not out or out[-1] != WILDCARD:
                out.append(WILDCARD)
    if not out:
        return None

    while len(out) > 1 and out[-1] == WILDCARD:
        out.pop()
    merged = ' '.join(out)
    return merged if merged != old_tpl else None


def similarity(a: str, b: str) -> float:
    from difflib import SequenceMatcher
    return SequenceMatcher(None, str(a), str(b)).ratio()
