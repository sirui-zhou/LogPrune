import re

WILD = '<*>'


def _rx(tpl):
    pat = re.escape(tpl).replace(re.escape(WILD), r'\S+')
    return re.compile('^' + pat + '$')


def merge_paren(tpl, rows):
    t = str(tpl)
    if '(' not in t or ')' not in t:
        return t
    out = t
    for m in re.finditer(r'\(([^()]*)\)', t):
        inner = m.group(1).strip()
        if not inner:
            continue
        if WILD not in inner:
            continue
        pat = re.escape(t[:m.start(1)]).replace(re.escape(WILD), r'\S+')\
            + '(.*?)' + re.escape(t[m.end(1):]).replace(re.escape(WILD), r'\S+')
        try:
            rx = re.compile('^' + pat + '$')
        except re.error:
            continue
        seen = set()
        hit = 0
        for r in rows:
            mm = rx.match(str(r))
            if mm is None:
                continue
            hit += 1
            seen.add(mm.group(1).strip())
            if len(seen) > 1:
                break
        if hit >= 3 and len(seen) > 1:
            out = out[:m.start(1)] + WILD + out[m.end(1):]
            break
    return out
