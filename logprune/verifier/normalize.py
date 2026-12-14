from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

WILDCARD = '<*>'


AFFIX_CLASS = "()[]{}.,;:!?'\""
AFFIX_RE = re.compile(
    r'^(?P<pre>[' + re.escape(AFFIX_CLASS) + r']*)'
    r'(?P<core>.*?)'
    r'(?P<suf>[' + re.escape(AFFIX_CLASS) + r']*)$',
    re.S,
)


FRAGMENT_SEPARATORS = r'[#.\-:]'


@dataclass
class NormalizeConfig:

    merge_fragments: bool = True
    restore_affix: bool = True
    legacy_post: bool = False


    merge_rounds: int = 6

    affix_ratio: float = 1.0
    affix_min_rows: int = 10


def merge_fragments(tpl: str, wildcard: str = WILDCARD,
                    rounds: int = 6) -> str:
    t = str(tpl)
    pattern = re.compile(
        re.escape(wildcard) + r'(?:' + FRAGMENT_SEPARATORS + r'{1,3})' + re.escape(wildcard)
    )
    for _ in range(max(rounds, 1)):
        nxt = pattern.sub(wildcard, t)
        if nxt == t:
            break
        t = nxt
    return re.sub(r'\s+', ' ', t).strip()


def restore_affix(tpl: str, rows: Sequence[str], wildcard: str = WILDCARD,
                  ratio: float = 1.0, min_rows: int = 10) -> str:
    rows = [str(r).split() for r in rows]
    toks = str(tpl).split()
    n = len(toks)
    aligned = [r for r in rows if len(r) == n]
    if len(aligned) < min_rows:
        return tpl

    changed = False
    out = list(toks)
    for i, tok in enumerate(toks):
        if tok != wildcard:
            continue
        pres, sufs = {}, {}
        for r in aligned:
            m = AFFIX_RE.match(r[i])
            if not m:
                continue
            pres[m.group('pre')] = pres.get(m.group('pre'), 0) + 1
            sufs[m.group('suf')] = sufs.get(m.group('suf'), 0) + 1
        if not pres:
            continue
        pre, pc = max(pres.items(), key=lambda kv: kv[1])
        suf, sc = max(sufs.items(), key=lambda kv: kv[1])
        need = ratio * len(aligned)
        if pc >= need and sc >= need and (pre or suf):
            out[i] = pre + wildcard + suf
            changed = True
    return re.sub(r'\s+', ' ', ' '.join(out)).strip() if changed else tpl



def legacy_post(templates: Sequence[str]) -> List[str]:
    try:
        import sys
        from logprune.verifier.normops import pp_fixed
    except ImportError as exc:
        raise RuntimeError(
            'legacy_post requires DualParser.template_norm.pp_fixed'
        ) from exc
    return [pp_fixed(str(t)) for t in templates]


def normalize_template(tpl: str, rows: Optional[Sequence[str]] = None,
                       cfg: Optional[NormalizeConfig] = None,
                       wildcard: str = WILDCARD) -> str:
    cfg = cfg or NormalizeConfig()
    t = str(tpl)
    if cfg.merge_fragments:
        t = merge_fragments(t, wildcard, cfg.merge_rounds)
    if cfg.restore_affix and rows:
        t = restore_affix(t, rows, wildcard, cfg.affix_ratio, cfg.affix_min_rows)
    return t


def normalize_templates(templates: Dict[str, str],
                        rows_of: Dict[str, Sequence[str]],
                        cfg: Optional[NormalizeConfig] = None,
                        wildcard: str = WILDCARD) -> Dict[str, str]:
    cfg = cfg or NormalizeConfig()
    out = {k: normalize_template(v, rows_of.get(k), cfg, wildcard)
           for k, v in templates.items()}
    if cfg.legacy_post:
        keys = list(out)
        vals = legacy_post([out[k] for k in keys])
        out = dict(zip(keys, vals))
    return out
