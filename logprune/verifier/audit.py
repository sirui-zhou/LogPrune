from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from logprune.verifier.normalize import WILDCARD
from logprune.verifier.check import canon_wildcards, literals, match_spans, verify

_BRACKETS = {'(': ')', '[': ']', '{': '}'}
_PRINTABLE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f]')


@dataclass(frozen=True)
class Finding:
    check: str
    ok: bool
    severity: str
    evidence: Dict = field(default_factory=dict)
    note: str = ''


@dataclass
class Audit:
    cand: str
    old: str
    n_rows: int
    findings: List[Finding]
    decision: Dict

    def get(self, check: str) -> Finding:
        for f in self.findings:
            if f.check == check:
                return f
        raise KeyError(check)

    @property
    def flags(self) -> List[str]:
        return [f.check for f in self.findings if not f.ok and f.severity != 'info']

    def to_dict(self) -> Dict:
        return {'cand': self.cand, 'old': self.old, 'n_rows': self.n_rows,
                'decision': self.decision, 'flags': self.flags,
                'findings': [{'check': f.check, 'ok': f.ok, 'severity': f.severity,
                              'note': f.note, 'evidence': f.evidence}
                             for f in self.findings]}





_TRUNCATED_W = re.compile(r'<\*(?!>)')
_EMPTY_W = re.compile(r'<>')
_UNCANON_W = re.compile(r'\{[^}]*\*[^}]*\}')
_ALNUM_EMBED = re.compile(r'([A-Za-z0-9])' + re.escape(WILDCARD)
                          + r'|' + re.escape(WILDCARD) + r'([A-Za-z0-9])')


def _net(s: str, left: str, right: str) -> int:
    return s.count(left) - s.count(right)


def check_format(cand: str, old: str) -> Finding:
    c, o = str(cand), str(old)
    issues: List[Dict] = []

    def add(level, type_, detail, **kw):
        issues.append(dict(type=type_, level=level, detail=detail, **kw))

    if not c.strip():
        add('error', 'empty', '候选为空')
    if _PRINTABLE.search(c):
        add('error', 'control_char', '含控制字符')
    if '\t' in c:
        add('error', 'tab', '含制表符')
    if c != c.strip():
        add('warn', 'padding', '首尾有空白')


    trunc = len(_TRUNCATED_W.findall(c)) - len(_TRUNCATED_W.findall(o))
    if trunc > 0:
        add('error', 'truncated_wildcard', '通配符被截断', delta=trunc)
    empty_w = c.count('<>') - o.count('<>')
    if empty_w > 0:
        add('error', 'empty_wildcard', '出现 <> 空通配符', delta=empty_w)
    uncanon = len(_UNCANON_W.findall(c)) - len(_UNCANON_W.findall(o))
    if uncanon > 0:
        add('warn', 'uncanonical_wildcard', '通配符写法未归一',
            samples=_UNCANON_W.findall(c)[:3], delta=uncanon)


    for left, right in _BRACKETS.items():
        d = _net(c, left, right) - _net(o, left, right)
        if d:
            add('warn', 'introduced_unbalanced', '括号配平被改动',
                pair=left + right, delta=d)
    if c.count('"') % 2 != o.count('"') % 2:
        add('warn', 'introduced_odd_quote', '双引号奇偶被改动',
            old=o.count('"'), new=c.count('"'))

    emb = len(_ALNUM_EMBED.findall(c)) - len(_ALNUM_EMBED.findall(o))
    if emb > 0:
        add('warn', 'embedded_wildcard', '通配符与字母数字粘连', delta=emb)

    runs = re.findall(r'(?:' + re.escape(WILDCARD) + r'\s*){3,}', c)
    if runs:
        add('info', 'wildcard_run', '连续通配符 ≥3', n=len(runs))

    n_old, n_new = len(o.split()), len(c.split())
    if n_new == 0:
        add('error', 'no_token', '切不出 token')
    elif n_old and abs(n_new - n_old) / n_old > 0.2 and abs(n_new - n_old) > 2:
        add('warn', 'length_drift', 'token 数漂移', old=n_old, new=n_new)

    if c.strip() == o.strip():
        add('info', 'identical', '与原模板相同')

    errors = [x for x in issues if x['level'] == 'error']
    warns = [x for x in issues if x['level'] == 'warn']
    sev = 'error' if errors else ('warn' if warns else 'info')
    return Finding('FORMAT', not (errors or warns), sev,
                   {'issues': issues, 'n_tokens': n_new, 'n_wildcards': c.count(WILDCARD),
                    'initiated_by_generation': [x['type'] for x in issues
                                                if x['level'] in ('error', 'warn')]},
                   '格式无异常' if not (errors or warns)
                   else '生成形变 %d 项' % len(errors + warns))



def check_source(cand: str, old: str, rows: Sequence[str]) -> Finding:
    c = canon_wildcards(str(cand))
    rows = [str(r) for r in rows]
    items = []
    for frag in literals(c):
        lit = frag.strip()
        if not lit:
            continue
        rec = {'literal': lit, 'origin': None, 'row': None, 'offset': None,
               'window': None}
        if lit in str(old):
            rec['origin'] = 'inherited'
        for i, r in enumerate(rows):
            pos = r.find(lit)
            if pos >= 0:
                if rec['origin'] != 'inherited':
                    rec['origin'] = 'observed'
                rec['row'] = i
                rec['offset'] = pos
                lo = max(0, pos - 12)
                rec['window'] = r[lo:pos + len(lit) + 12]
                break
        if rec['origin'] is None:
            rec['origin'] = 'unsourced'
        items.append(rec)

    missing = [x for x in items if x['origin'] == 'unsourced']
    observed = [x for x in items if x['origin'] == 'observed']
    return Finding('SOURCE', not missing, 'error' if missing else 'info',
                   {'n_literal': len(items), 'n_unsourced': len(missing),
                    'n_new_from_logs': len(observed),
                    'unsourced': [x['literal'] for x in missing][:8],
                    'items': items[:40]},
                   '全部字面有日志来源（新增 %d 个）' % len(observed) if not missing
                   else '无源字面 %d 个：%s' % (len(missing),
                                               ' / '.join(x['literal'] for x in missing[:3])))



def check_replay(cand: str, rows: Sequence[str]) -> Finding:
    rows = [str(r) for r in rows]
    fails = []
    n_ok = 0
    c = canon_wildcards(str(cand))
    lits = [f.strip() for f in literals(c) if f.strip()]
    for i, r in enumerate(rows):
        vr = verify(c, r)
        if vr.ok:
            n_ok += 1
            continue
        rec = {'row': i, 'reason': vr.reason}
        for lit in lits:
            if lit not in r:
                rec['missing_literal'] = lit
                break
        spans = match_spans(c, r) if WILDCARD in c else None
        if spans:
            rec['captures'] = spans[:6]
            rec['empty_capture'] = sum(1 for s in spans if not s)
        rec['sample'] = r[:120]
        fails.append(rec)
    cov = n_ok / float(len(rows)) if rows else 0.0
    return Finding('REPLAY', bool(n_ok) and not fails, 'info',
                   {'coverage': cov, 'n': len(rows), 'n_failed': len(fails),
                    'failed': fails[:5]},
                   '回放 %d/%d（%.1f%%）' % (n_ok, len(rows), cov * 100)
                   + ('' if not fails else '，首个失败原因 %s' % fails[0]['reason']))



def check_stability(cand: str, rows: Sequence[str], k: int = 2,
                    samples: int = 5, size: int = 10, seed: int = 2026) -> Finding:
    rows = [str(r) for r in rows]
    if len(rows) < 4:
        return Finding('STABILITY', True, 'info', {'n': len(rows), 'note': '簇太小'},
                       '簇含 %d 行，不做子集诊断' % len(rows))

    def cov(sub):
        if not sub:
            return 0.0
        return sum(1 for r in sub if verify(cand, r).ok) / float(len(sub))

    folds = [cov(rows[i::k]) for i in range(k)]
    rnd = random.Random(seed)
    boots = []
    for _ in range(samples):
        sub = rnd.sample(rows, min(size, len(rows)))
        boots.append(cov(sub))
    all_cov = [x for x in folds + boots if x is not None]
    spread = max(all_cov) - min(all_cov)
    return Finding('STABILITY', True, 'info',
                   {'folds': folds, 'subsets': boots, 'spread': spread,
                    'min': min(all_cov), 'max': max(all_cov), 'n': len(rows)},
                   '折覆盖 %s，子集最差 %.1f%%／最好 %.1f%%，极差 %.1f 个点'
                   % ('/'.join('%.1f' % (x * 100) for x in folds),
                      min(all_cov) * 100, max(all_cov) * 100, spread * 100))



def audit_candidate(cand: str, old: str, rows: Sequence[str],
                    c1: bool = None) -> Audit:
    f_format = check_format(cand, old)
    f_source = check_source(cand, old, rows)
    f_replay = check_replay(cand, rows)
    f_stab = check_stability(cand, rows)
    if c1 is None:
        c1 = f_source.ok
    return Audit(str(cand), str(old), len(rows),
                 [f_format, f_source, f_replay, f_stab],
                 {'accept': bool(c1), 'rule': 'C1'})


def explain(a: Audit) -> str:
    lines = ['候选：%s' % a.cand[:150],
             '原模板：%s' % a.old[:150],
             '裁决：C1 %s（唯一决策依据）' % ('通过' if a.decision['accept'] else '不通过')]
    for f in a.findings:
        lines.append('[%s] %s — %s' % (f.check, 'OK' if f.ok else 'FLAG', f.note))
        if f.check == 'SOURCE':
            for it in f.evidence['items']:
                if it['origin'] == 'unsourced':
                    lines.append('    无源：%r' % it['literal'])
                elif it['origin'] == 'observed':
                    lines.append('    新增：%r ← 第%d行 @%d「%s」'
                                 % (it['literal'], it['row'], it['offset'], it['window']))
        elif f.check == 'REPLAY' and f.evidence['failed']:
            for x in f.evidence['failed']:
                lines.append('    失败 第%d行 %s%s'
                             % (x['row'], x['reason'],
                                '，缺 %r' % x['missing_literal'] if 'missing_literal' in x else ''))
    return '\n'.join(lines)
