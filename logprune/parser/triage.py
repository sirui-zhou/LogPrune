import re
from typing import List, Optional, Sequence

WILD = '<*>'

REASK_PROMPT = '\n'.join([
    'Below are {n} log templates. Each one failed to match some of its own',
    'messages. Up to three sample messages from the same cluster are shown.',
    '',
    'Fix each template so that it matches every message of its cluster.',
    '',
    'Rules:',
    '1. Every word you keep must appear in the messages verbatim.',
    '2. A value that differs between the messages becomes <*>.',
    '3. Do not drop words that are identical in all the messages unless they',
    '   are shown to vary.',
    '',
    'Output one line per corrected template as "N: corrected template".',
    'Include a line only if you changed it. No other text.',
    '',
    '{items}',
])


def _replay(tpl: str, row: str) -> bool:
    pat = re.escape(tpl).replace(re.escape(WILD), r'\S+')
    return re.match('^' + pat + '$', str(row)) is not None


def _lits(tpl: str) -> List[str]:
    return [x for x in str(tpl).replace(WILD, '\x00').split('\x00') if x.strip()]


def suspect(base: str, cand: str, rows: Sequence[str]) -> Optional[str]:
    if not cand or cand == base:
        return None
    n = len(rows)
    if not n:
        return None

    hit = sum(1 for r in rows if _replay(cand, r))
    if hit < n:
        return ('matches only %d of %d cluster messages; make the variable '
                'parts wildcards' % (hit, n))

    bl, cl = _lits(base), _lits(cand)
    dropped = [t for t in bl if t not in ' '.join(cl)]
    if len(dropped) >= 2:
        return ('drops stable words: %s' % ', '.join(dropped[:4]))

    if not cl:
        return 'template is entirely wildcards'
    return None


def build_prompt(sus: Sequence[tuple], msgs: Sequence[str],
                 msg_chars: int = 220, tpl_chars: int = 220) -> str:
    blocks = []
    for i, (tpl, idxs, cand, why) in enumerate(sus):
        ex = ' || '.join(str(msgs[j])[:msg_chars] for j in list(idxs)[:3])
        blocks.append('%d.\n   messages : %s\n   current  : %s\n   problem  : %s'
                      % (i + 1, ex, str(cand)[:tpl_chars], why))
    return REASK_PROMPT.format(n=len(sus), items='\n'.join(blocks))
