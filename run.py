import json
import os
import re
import sys
import time

W = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, W)

try:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
except Exception:
    torch = None
    AutoModelForSeq2SeqLM = AutoTokenizer = None

from logprune import cluster, llm
from logprune.light_parser import DrainPlus, rows_of_templates
from logprune.normalize import WILDCARD
from logprune import postprocess as PP
from logprune.repair import (PROMPT, _ITEM as ITEM_TPL, admit,
                             coverage, group_by_template, parse_numbered,
                             repair_apply, select_budgeted_groups)
from logprune.small_gate import cluster_features, fit_gate
try:
    from run_hybrid_tuned import small_repair
except Exception:
    small_repair = None


PROMPT_CONV = '\n'.join([
    'Below are {n} log templates produced by an automatic parser.',
    'Some are WRONG: they mask symbols that should stay, or keep values that',
    'should be masked.',
    '',
    'Fix the ones that are wrong. Follow these conventions exactly:',
    '',
    '1. A value that changes between messages of the same event is <*>.',
    '2. Constants of the fixed message (words, punctuation, separators) stay.',
    '3. A key=value pair whose value is empty is masked as a whole:',
    '   "logname=" -> "<*>", "ruser=" -> "<*>".',
    '4. When the value is present, only the value is masked:',
    '   "uid=0" -> "uid=<*>".',
    '5. Placeholder words are values: unknown, none, null, N/A, - .',
    '6. Host names, device names, interface names and model names are values:',
    '   InfiniHost0, en0, wl0, node-230, Pentium III.',
    '7. Everything inside one pair of parentheses is a single <*>:',
    '   "(run-parts /etc/cron.hourly)" -> "(<*>)".',
    '8. A token made of letters, a hyphen or underscore, and digits is one value:',
    '   "node-230" -> "<*>", "blk_123" -> "<*>".',
    '',
    'Output one line per corrected template as "N: corrected template".',
    'Include a line only if you changed it. No other text.',
    '',
    '{items}',
])


CONV_RULES = {
    '1': 'A value that changes between messages of the same event is <*>.',
    '2': 'Constants of the fixed message (words, punctuation) stay as written.',
    '3': 'A key=value pair whose value is empty is masked as a whole: '
         '"logname=" -> "<*>".',
    '4': 'When the value is present, only the value is masked: '
         '"uid=0" -> "uid=<*>".',
    '5': 'Placeholder words are values: unknown, none, null, N/A, -.',
    '6': 'Host names, device names, interface names and model names are '
         'values: InfiniHost0, en0, wl0, node-230, Pentium III.',
    '7': 'Everything inside one pair of parentheses is a single <*>: '
         '"(run-parts /etc/cron.hourly)" -> "(<*>)".',
    '8': 'A token of letters plus a hyphen or underscore plus digits is one '
         'value: "node-230" -> "<*>", "blk_123" -> "<*>".',
}



CONV_RULES_CLEAN = {
    '1': 'A value that changes between messages of the same event is <*>.',
    '2': 'Constants of the fixed message (words, punctuation) stay as written.',
    '3': 'A key=value pair whose value is empty is masked as one whole token.',
    '4': 'When the value is present, only the value part is masked; the key stays.',
    '5': 'Placeholder words standing for a missing or unknown value are values.',
    '6': 'Names of hosts, network interfaces, devices and hardware models are '
         'values, even when they look like ordinary words.',
    '7': 'Everything inside one pair of parentheses is one single <*>.',
    '8': 'A single token that mixes letters with digits and is used as an '
         'identifier is one whole value.',
    '9': 'The event name or verb phrase of the message is part of the fixed '
         'text and must stay as written: "VM Resumed" -> "VM Resumed", '
         '"Terminating instance" -> "Terminating instance".',
}


def _fewshot_block(groups, msgs, gt, k, seed=0):
    import random as _rnd
    keys = sorted(groups.keys())
    _rnd.Random(seed).shuffle(keys)
    lines, used = [], set()
    for t0 in keys:
        if len(used) >= k:
            break
        idxs = groups[t0]
        g = gt[idxs[0]] if idxs else ''
        lines.append('  message  : %s\n  template : %s'
                     % (str(msgs[idxs[0]])[:200], str(g)[:200]))
        used.update(idxs)
    return '\n'.join(lines), used


def _fix_restores(tpl, base, rows):
    b, c = str(base).split(), str(tpl).split()
    if len(b) != len(c) or not b:
        return tpl
    rt = [r.split() for r in rows if len(str(r).split()) == len(b)]
    out = list(c)
    for i, (x, y) in enumerate(zip(b, c)):
        if x != '<*>' or y == '<*>':
            continue
        vals = {t[i] for t in rt}
        if len(vals) > 1:
            out[i] = '<*>'
    return ' '.join(out)


def _evidence(tpl, rows, max_msgs=3, max_pos=3):
    toks = [str(r).split() for r in rows]
    tp = str(tpl).split()
    L = len(tp)
    wc = [i for i, t in enumerate(tp) if t == '<*>']
    same = [(k, t) for k, t in enumerate(toks) if len(t) == L]

    def cap(t):
        return sum(len(t[i]) for i in wc if i < len(t))

    picks = []
    if same:
        short = min(same, key=lambda x: cap(x[1]))
        long_ = max(same, key=lambda x: cap(x[1]))
        picks = [rows[short[0]], rows[long_[0]]]
    diff = [k for k, t in enumerate(toks) if len(t) != L]
    if diff:
        picks.append(rows[diff[0]])
    else:
        eq = [k for k, t in enumerate(toks) if '=' in ' '.join(t)]
        if eq and len(picks) < max_msgs:
            picks.append(rows[eq[0]])
    seen, uniq = set(), []
    for m in picks:
        if m not in seen:
            seen.add(m)
            uniq.append(m)

    parts = []
    if same and len(same) > 1:
        for i in range(L):
            vals = {t[i] for _k, t in same if i < len(t)}
            if len(vals) < 2:
                continue
            sv = sorted(vals)
            parts.append('p%d:%s..%s(%d)' % (i + 1, sv[0][:12], sv[-1][:12],
                                             len(vals)))
            if len(parts) >= max_pos:
                break
    hint = ' '.join(parts) if parts else 'all positions stable'
    return uniq[:max_msgs], hint


def _profile(tpl, rows, max_vals=4, max_pos=8):
    toks = str(tpl).split()
    L = len(toks)
    if not L:
        return '(none)'
    cols = {}
    for r in rows:
        rt = str(r).split()
        if len(rt) != L:
            continue
        for i, t in enumerate(rt):
            if toks[i] == '<*>':
                continue
            cols.setdefault(i, set()).add(t)
    parts = []
    for i in sorted(cols):
        vals = cols[i]
        if len(vals) < 2:
            continue
        shown = '|'.join(sorted(vals)[:max_vals])
        parts.append('p%d={%s}' % (i + 1, shown))
        if len(parts) >= max_pos:
            break
    return '; '.join(parts) if parts else '(none)'


EDIT_PROMPT = chr(10).join([
    'Below are {n} log templates produced by an automatic parser.',
    'Each item lists the template as numbered tokens, together with one',
    'representative message from the cluster.',
    '',
    'You may only edit existing positions:',
    '- mask k        : replace token k by <*>',
    '- unmask k=word : replace token k by the word (it must occur in the message)',
    'Do not add, remove, merge or reorder tokens.',
    '',
    'Follow these conventions exactly:',
    '{rules}',
    '',
    'Output one line per changed item as "N: mask 6" or "N: mask 6, unmask 4=closed".',
    'Include a line only if you changed something. No other text.',
    '',
    '{items}',
])



def _CONV_RULES_TEXT():
    t = build_conv_prompt()
    head = t.split('Follow these conventions exactly:')[1]
    return head.split('Output one line per corrected template')[0].strip()

SELFICL_PROMPT = chr(10).join([
    'Below are examples of templates that were confirmed correct for this',
    'system, each with one message from the cluster it covers:',
    '',
    '{demos}',
    '',
    'The templates below failed verification against their own messages.',
    'Correct them so that every message of the cluster is reproduced.',
    '',
    'Rules:',
    '- every word you keep must appear in the messages verbatim;',
    '- a value that differs between messages becomes <*>;',
    '- do not invent words.',
    '',
    'Output one line per corrected template as "N: corrected template".',
    '',
    '{items}',
])


def build_conv_prompt(n_rules=None):
    table = (CONV_RULES_CLEAN if os.environ.get('CONV_SET') == 'clean'
             else CONV_RULES)
    keys = (n_rules or os.environ.get('CONV_RULES', '1,2,3,4,5,6,7,8')).split(',')
    keys = [k.strip() for k in keys if k.strip() in table]
    rules = '\n'.join('%d. %s' % (i, table[k]) for i, k in enumerate(keys, 1))
    return ('\n'.join([
        'Below are {n} log templates produced by an automatic parser.',
        'Some are WRONG: they mask symbols that should stay, or keep values',
        'that should be masked.',
        '',
        'Fix the ones that are wrong. Follow these conventions exactly:',
        '',
        rules,
        '',
        'Output one line per corrected template as "N: corrected template".',
        'Include a line only if you changed it. No other text.',
        '',
        '{items}',
    ]))


SCREEN_PROMPT = '\n'.join([
    'Below are {n} log templates produced by an automatic parser.',
    'Some are WRONG: they mask symbols that should stay, or keep values',
    'that should be masked. You cannot see the original messages yet.',
    '',
    'List ONLY the numbers of the templates that you believe are wrong.',
    'Answer with a comma-separated list of numbers, e.g. "3, 17, 42".',
    'If none, answer "none". No other text.',
    '',
    '{items}',
])


PROMPT_CONV2 = '\n'.join([
    'Below are {n} log templates produced by an automatic parser.',
    'Some are WRONG: they mask symbols that should stay, or keep values that',
    'should be masked.',
    '',
    'Fix the ones that are wrong. Follow these conventions exactly:',
    '',
    '1. A value that changes between messages of the same event is <*>.',
    '2. Constants of the fixed message (words, punctuation, separators) stay.',
    '3. A key=value pair whose value is empty is masked as a whole:',
    '   "logname=" -> "<*>", "ruser=" -> "<*>".',
    '4. When the value is present, only the value is masked:',
    '   "uid=0" -> "uid=<*>".',
    '5. Placeholder words are values: unknown, none, null, N/A, - .',
    '8. A token made of letters, a hyphen or underscore, and digits is one value:',
    '   "node-230" -> "<*>", "blk_123" -> "<*>".',
    '',
    'Output one line per corrected template as "N: corrected template".',
    'Include a line only if you changed it. No other text.',
    '',
    '{items}',
])

PROMPT_ONLY = '\n'.join([
    'Below are {n} log templates produced by an automatic parser.',
    'Some are WRONG: they may mask symbols that should stay, or keep values',
    'that should be masked.',
    '',
    'Fix the ones that are wrong so that:',
    '- every value that changes between messages of the same event becomes <*>',
    '- every word or symbol that is part of the fixed message stays as written',
    '',
    'Output ONLY the templates you changed, one per line, as',
    '"N: corrected template". Skip every template you leave unchanged.',
    'If nothing needs changing, output NOTHING.',
    '',
    '{items}',
])

DS = ['Apache', 'BGL', 'Hadoop', 'HDFS', 'HealthApp', 'HPC', 'Linux', 'Mac',
      'OpenSSH', 'OpenStack', 'Proxifier', 'Spark', 'Thunderbird', 'Zookeeper']
SMALL = os.environ.get('SMALL_MODEL',
                       os.path.join(W, 'models_t5', 'flan-distill'))
OUTDIR = os.path.join(W, os.environ.get('PRED_DIR', '_pred_noover'))
META = os.path.join(
    W, os.environ.get('META_OUT', '_collab_cost.json')
)
def similar_order(items, tau=0.55):
    from difflib import SequenceMatcher
    groups = []
    for it in items:
        for g in groups:
            if any(SequenceMatcher(None, it[0], t).ratio() >= tau for t, _i in g):
                g.append(it)
                break
        else:
            groups.append([it])
    groups.sort(key=lambda g: -sum(len(i) for _t, i in g))
    out = []
    for g in groups:
        out.extend(g)
    return out


MAX_CLUSTERS = int(os.environ.get('MAX_CLUSTERS', '150'))
MSG_CHARS = int(os.environ.get('MSG_CHARS', '220'))
TPL_CHARS = int(os.environ.get('TPL_CHARS', '220'))
COMPACT_ITEM = bool(os.environ.get('COMPACT_ITEM'))
TOP_BIG = int(os.environ.get('TOP_BIG', '80'))
BIG_PROMPT_CHAR_BUDGET = int(
    os.environ.get('BIG_PROMPT_CHAR_BUDGET', '8000')
)


def one_call(prompt, n):
    max_tokens = int(os.environ.get('BIG_MAX_TOKENS', '8192'))
    temp = float(os.environ.get('BIG_TEMPERATURE', '0'))
    return llm.chat(prompt, max_tokens=max(max_tokens, 80 * max(n, 1)),
                    backend='deepseek', temperature=temp)


def load_gate_training_data(path):
    records = []
    with open(path, encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError('invalid gate data on line %d' % line_number) from error
            if not {'dataset', 'features', 'label'}.issubset(record):
                raise ValueError('incomplete gate data on line %d' % line_number)
            records.append(record)
    if not records:
        raise ValueError('gate training data is empty: ' + path)
    return records


MASKVEC_PROMPT = chr(10).join([
    'Each item is a log template split into numbered tokens.',
    'Decide which tokens are VALUES and must be masked as <*>.',
    'A token is a value if it can differ between two systems, two machines,',
    'two runs, or two occurrences of the same event: numbers, ids, hostnames,',
    'interface names, device identifiers, addresses, paths, model names.',
    'A token stays if it is part of the fixed message text.',
    '',
    'Answer with one line per item:',
    '"N: <bitstring>" where the k-th character is 1 if token k is a value,',
    '0 if it stays. Length must equal the token count. No other text.',
    '',
    '{items}',
])


def build_maskvec_items(top):
    blocks = []
    for i, (tpl, _idx) in enumerate(top):
        toks = str(tpl).split()
        shown = ' '.join('%d:%s' % (k, t) for k, t in enumerate(toks[:40]))
        blocks.append('%d.(%d tokens) %s' % (i + 1, len(toks), shown))
    return chr(10).join(blocks)


def t5_energy_probs(model, tok, dev, msgs, items, batch=8):
    import torch as _t
    from run_hybrid_tuned import TPL as _TPL, PH as _PH
    if not items:
        return {}
    texts = [_TPL.format(msg=msgs[idx[0]][:380],
                         tpl=str(t).replace(WILDCARD, _PH)[:300])
             for t, idx in items]
    scores = []
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        b = tok(texts[i:i + batch], return_tensors='pt', truncation=True,
                max_length=320, padding=True).to(dev)
        tgt = tok([str(t).replace(WILDCARD, _PH) for t, _ in chunk],
                  return_tensors='pt', truncation=True, max_length=160,
                  padding=True).to(dev)
        lab = tgt['input_ids'].clone()
        lab[lab == tok.pad_token_id] = -100
        with _t.no_grad():
            out = model(**b, labels=lab)
            lp = _t.log_softmax(out.logits.float(), dim=-1)
            gold = lp.gather(2, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            mask = (lab != -100).float()
            nll = -(gold * mask).sum(1) / mask.sum(1).clamp(min=1)
        scores.extend(float(x) for x in nll)
    lo, hi = min(scores), max(scores)
    span = max(hi - lo, 1e-9)
    return {t: (s - lo) / span for (t, _i), s in zip(items, scores)}


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = model = None
    need_small = (os.environ.get('NO_LOCAL_MODEL') != '1'
                  or os.environ.get('ENERGY_ROUTE') == '1')
    if need_small:
        tok = AutoTokenizer.from_pretrained(SMALL)
        model = AutoModelForSeq2SeqLM.from_pretrained(SMALL).to(dev).eval()
    else:
        print('  [small] 未加载本地模型（NO_LOCAL_MODEL=1 且未启用 ENERGY_ROUTE）',
              flush=True)
    gate_data_path = os.environ.get('SMALL_GATE_DATA')
    gate_records = load_gate_training_data(gate_data_path) if gate_data_path else None
    gate_threshold = float(os.environ.get('SMALL_GATE_THRESHOLD', '0.5'))
    if not 0.0 <= gate_threshold <= 1.0:
        raise ValueError('SMALL_GATE_THRESHOLD must be between 0 and 1')

    meta = []
    print('  %-12s %6s %7s %7s %7s %9s %9s %8s'
          % ('数据集', 'T5簇', 'T5采纳', '待升级', '大模型改',
             '输入tok', '输出tok', '本地s'))
    print('  ' + '-' * 76)
    only = os.environ.get('ONLY_DS', '')
    todo = [d for d in DS if d in only.split(',')] if only else DS
    for ds in todo:
        llm.set_tag(ds)
        inp = cluster.load_drain(ds)
        msgs = [str(x) for x in inp.contents]
        raw = [str(t) for t in inp.templates]
        if os.environ.get('SPLIT_IMPURE') == '1':
            sys.path.insert(0, W)
            import templates as _R
            from logprune.grouping import split_and_rebuild
            row_tpl, _ns, _nb = split_and_rebuild(inp.clusters, msgs,
                                                  _R.build_rex(ds))
            raw = [str(t) for t in row_tpl]
        base = DrainPlus(ds, raw, rows_of_templates(msgs, raw)).parse()
        all_groups = group_by_template(base)
        candidates = sorted(all_groups.items(),
                            key=lambda kv: -len(kv[1]))[:MAX_CLUSTERS]
        ordered = candidates
        gate_selected = len(candidates)
        if gate_records is not None:
            gate_train = [record for record in gate_records
                          if record['dataset'] != ds]
            gate = fit_gate(gate_train, threshold=gate_threshold)
            ordered = [
                (tpl, indices) for tpl, indices in candidates
                if gate.select(cluster_features(tpl, [msgs[j] for j in indices]))
            ]
            gate_selected = len(ordered)

        t0 = time.time()
        if os.environ.get('NO_LOCAL_MODEL') == '1':
            A, _n = list(base), 0
        else:
            A, _n = small_repair(model, tok, dev, msgs, base, ordered)
        local_s = time.time() - t0

        m_s = {}
        for tpl, idx in ordered:
            rows = [msgs[j] for j in idx]
            cand = None
            for j in idx:
                if A[j] != base[j]:
                    cand = A[j]
                    break
            if cand is not None and admit(cand, tpl, rows, 0.9)[0]:
                m_s[tpl] = cand
        after = repair_apply(base, m_s)


        cand_top = [(t, ids) for t, ids in
                    sorted(all_groups.items(), key=lambda kv: -len(kv[1]))
                    if t not in m_s]
        item_template = '%d|%s||%s' if COMPACT_ITEM else ITEM_TPL
        if os.environ.get('ENERGY_ROUTE') == '1':

            pool = cand_top[:max(TOP_BIG * 3, 60)]
            probs = t5_energy_probs(model, tok, dev, msgs, pool)
            pool = sorted(pool, key=lambda it: -(len(it[1]) * probs.get(it[0], 0.0)))
            budgeted = []
            chars = 0
            for tpl, idxs in pool:
                item_len = len(item_template % (1, '', tpl[:TPL_CHARS]))
                if len(budgeted) >= TOP_BIG or chars + item_len > BIG_PROMPT_CHAR_BUDGET:
                    continue
                budgeted.append((tpl, idxs))
                chars += item_len
        else:
            budgeted = select_budgeted_groups(
                dict(cand_top), msgs, max_items=TOP_BIG,
                max_prompt_chars=BIG_PROMPT_CHAR_BUDGET,
                message_chars=MSG_CHARS, template_chars=TPL_CHARS,
                item_template=item_template,
            )
        top = similar_order(budgeted)
        _rk = float(os.environ.get('ROUTE_K', '0') or 0)
        if 0 < _rk < 1 and top:
            import re as _re2
            _dg = _re2.compile(r'\d')

            def _score(it):
                _t, _ids = it
                _toks = str(_t).split()
                _lits = [x for x in _toks if x != '<*>']
                _d = sum(1 for x in _lits if _dg.search(x))
                _nowild = 1 if (not _toks or all(x == '<*>' for x in _toks)) else 0
                return (len(_ids) * (1 + _d), _nowild)

            _ordered = sorted(top, key=_score, reverse=True)
            _keep_n = max(1, int(round(_rk * len(_ordered))))
            top = _ordered[:_keep_n]
            print('    [route] 提交前 %.0f%% 簇（%d/%d）'
                  % (100 * _rk, len(top), len(_ordered)), flush=True)
        if os.environ.get('ORACLE_CHANGED') == '1':
            _oc = json.load(open('_oracle_changed.json', encoding='utf-8'))
            _want = set(_oc.get(ds, []))
            top = [it for it in top if str(it[0]) in _want]
            print('    [oracle] 只提交会变的簇 %d' % len(top), flush=True)
        if os.environ.get('NO_LLM') == '1':
            top = []
        m_big = {}
        _cache = None
        _cache_all = [(t, i) for t, i in top]
        if os.environ.get('CACHE') == '1':
            if os.environ.get('CACHE_INDEX', 'tree') == 'tree':
                from logprune.cache_tree import TemplateTree as _TC
            else:
                from logprune.cache import TemplateCache as _TC
            _cache = _TC(os.environ.get('CACHE_PATH', '_tpl_cache.json'))
            _keep = []
            _n_hit = 0
            for _tpl, _idx in top:
                _rows = [msgs[j] for j in _idx]
                _fin = _cache.lookup(_tpl, _rows)
                if _fin is not None:
                    m_big[_tpl] = _fin
                    _n_hit += 1
                else:
                    _keep.append((_tpl, _idx))
            top = _keep
            print('    [cache] 命中 %d，剩余提交 %d' % (_n_hit, len(top)), flush=True)
        if os.environ.get('PROMPT_VARIANT') == 'evi':
            import evi_items as _EVI
            _items = _EVI.evidence_items(top, msgs)
            _p = _EVI.build_prompt(len(top), _items)
            _r = one_call(_p, len(top))
            _got = {}
            for _k, _cand in parse_numbered(_r, len(top)).items():
                if 0 <= _k < len(top) and _cand.strip() != top[_k][0].strip():
                    _got[top[_k][0]] = _cand.replace(WILDCARD + WILDCARD, WILDCARD)
            _m = {}
            for _tpl, _c in _got.items():
                _idx = next(x for t, x in top if t == _tpl)
                if admit(_c, _tpl, [msgs[j] for j in _idx], 0.9)[0]:
                    _m[_tpl] = _c
            m_big.update(_m)
            print('    [证据式] 采纳 %d / %d' % (len(_m), len(top)), flush=True)
            top = []
        if os.environ.get('PROMPT_VARIANT') == 'edit' and top:
            import re as _re3
            _items = []
            for _i, (_tpl, _idx) in enumerate(top):
                _toks = str(_tpl).split()
                _num = ' '.join('%d=%s' % (_k + 1, _t) for _k, _t in enumerate(_toks))
                _items.append('%d.' % (_i + 1) + chr(10) +
                              '   message  : %s' % msgs[_idx[0]][:MSG_CHARS] + chr(10) +
                              '   tokens   : %s' % _num)
            _p = EDIT_PROMPT.format(n=len(top), items=chr(10).join(_items),
                                  rules=_CONV_RULES_TEXT())
            _r = one_call(_p, len(top))
            _got = parse_numbered(_r, len(top)) if _r else {}
            _n_c = 0
            for _i, (_tpl, _idx) in enumerate(top):
                _line = _got.get(_i)
                if not _line:
                    continue
                _toks = str(_tpl).split()
                _changed = False
                for _m in _re3.finditer(r'(mask|unmask)\s+([^,;]+)', _line, _re3.I):
                    _op = _m.group(1).lower()
                    for _part in _m.group(2).split():
                        _part = _part.strip()
                        if '=' in _part:
                            _pos, _word = _part.split('=', 1)
                        else:
                            _pos, _word = _part, None
                        _pos = _pos.strip().strip(',')
                        if not _pos.isdigit():
                            continue
                        _k = int(_pos) - 1
                        if not (0 <= _k < len(_toks)):
                            continue
                        if _op == 'mask' and _toks[_k] != '<*>':
                            _toks[_k] = '<*>'
                            _changed = True
                        elif _op == 'unmask' and _word and _toks[_k] == '<*>':
                            _rows = [msgs[j] for j in _idx]
                            if any(_word in _rr for _rr in _rows):
                                _toks[_k] = _word
                                _changed = True
                if _changed:
                    _new = ' '.join(_toks)
                    if _new != str(_tpl):
                        m_big[_tpl] = _new
                        _n_c += 1
            print('    [edit] 采纳改动 %d / %d' % (_n_c, len(top)), flush=True)
            top = []

        if os.environ.get('TWO_STAGE') == '1' and len(top) > 20:
            _st_items = '\n'.join('%d|%s' % (i + 1, tpl[:TPL_CHARS])
                                  for i, (tpl, idx) in enumerate(top))
            _st_p = SCREEN_PROMPT.format(n=len(top), items=_st_items)
            _r = one_call(_st_p, 200)
            _keep = set()
            for _num in re.findall(r'\d+', _r or ''):
                _k = int(_num) - 1
                if 0 <= _k < len(top):
                    _keep.add(_k)
            if _keep:
                top = [it for i, it in enumerate(top) if i in _keep]
            print('    [两级] 筛选后提交 %d / %d 簇' % (len(top), len(budgeted)),
                  flush=True)
        _sh = os.environ.get('SHUFFLE_ITEMS', '0')
        if _sh != '0':
            import random as _rnd
            top = list(top)
            _rnd.Random(int(_sh) * 31 + 7).shuffle(top)
        in_tok = out_tok = 0
        m_big = m_big or {}
        if top and os.environ.get('PROMPT_VARIANT') == 'maskvec':
            body = build_maskvec_items(top)
            pm = MASKVEC_PROMPT.format(items=body)
            usage_start = len(llm.USAGE_LOG)
            r = one_call(pm, len(top))
            usage_start2 = usage_start
            got = {}
            if r:
                for i, (tpl, idxs) in enumerate(top):
                    toks = str(tpl).split()
                    m = re.search(r'(?m)^\s*%d\s*[:.)]\s*([01]{1,80})\s*$'
                                  % (i + 1), r)
                    if not m:
                        continue
                    bits = m.group(1)
                    if len(bits) != len(toks):
                        continue
                    new_toks = [WILDCARD if b == '1' else t
                                for t, b in zip(toks, bits)]
                    cand = ' '.join(new_toks)
                    if cand == str(tpl):
                        continue
                    if admit(cand, tpl, [msgs[j] for j in idxs], 0.9)[0]:
                        got[tpl] = cand
            m_big.update(got)
            call_usage = llm.USAGE_LOG[usage_start:]
            in_tok += sum(int(row.get('prompt', 0)) for row in call_usage)
            out_tok += sum(int(row.get('completion', 0)) for row in call_usage)
            top = []
        if top:
            if os.environ.get('NO_MSG'):
                text = '\n'.join('%d|%s' % (i + 1, tpl[:TPL_CHARS])
                                 for i, (tpl, idx) in enumerate(top))
            elif COMPACT_ITEM:
                text = '\n'.join('%d|%s||%s' % (i + 1, msgs[idx[0]][:MSG_CHARS],
                                                tpl[:TPL_CHARS])
                                 for i, (tpl, idx) in enumerate(top))
            else:
                _k = int(os.environ.get('MSGS_PER_ITEM', '1'))
                _retr = os.environ.get('ICL_RETRIEVE') == '1'
                if _retr:
                    import icl_lib
                    lib = icl_lib.json.load(open(icl_lib.LIB, encoding='utf-8'))
                    blocks = []
                    for i, (tpl, idx) in enumerate(top):
                        pre = icl_lib.retrieve(tpl, exclude_ds=ds, k=1, lib=lib)
                        extra = ''
                        if pre:
                            extra = ('\n   precedent: %s\n           -> %s'
                                     % (pre[0]['src'][:160], pre[0]['dst'][:160]))
                        blocks.append('%d.%s\n   message  : %s\n   template : %s'
                                      % (i + 1, extra, msgs[idx[0]][:MSG_CHARS],
                                         tpl[:TPL_CHARS]))
                    text = '\n'.join(blocks)
                elif _k > 1:
                    text = '\n'.join(
                        '%d.\n   messages : %s\n   template : %s'
                        % (i + 1,
                           ' || '.join(msgs[j][:MSG_CHARS] for j in idx[:_k]),
                           tpl[:TPL_CHARS])
                        for i, (tpl, idx) in enumerate(top))
                elif os.environ.get('PROMPT_VARIANT') == 'evi2':
                    blocks = []
                    for i, (tpl, idx) in enumerate(top):
                        rows_i = [msgs[j] for j in idx]
                        ev, hint = _evidence(tpl, rows_i)
                        blocks.append('%d.\n   messages : %s\n   hint     : %s\n'
                                      '   template : %s'
                                      % (i + 1,
                                         ' || '.join(m[:MSG_CHARS] for m in ev),
                                         hint, tpl[:TPL_CHARS]))
                    text = '\n'.join(blocks)
                elif os.environ.get('PROMPT_VARIANT') == 'prof':
                    blocks = []
                    for i, (tpl, idx) in enumerate(top):
                        ex = ' || '.join(msgs[j][:MSG_CHARS] for j in idx[:3])
                        pr = _profile(tpl, [msgs[j] for j in idx])
                        blocks.append('%d.\n   messages : %s\n   profile  : %s\n'
                                      '   template : %s'
                                      % (i + 1, ex, pr, tpl[:TPL_CHARS]))
                    text = '\n'.join(blocks)
                else:
                    text = '\n'.join(ITEM_TPL % (i + 1, msgs[idx[0]][:MSG_CHARS],
                                                  tpl[:TPL_CHARS])
                                     for i, (tpl, idx) in enumerate(top))
            if os.environ.get('PROMPT_VARIANT') == 'conv3':

                _base_prompt = build_conv_prompt().replace(
                    'Include a line only if you changed it.',
                    'Omit every unchanged template completely - never '
                    'repeat it. If nothing needs changing, output: NONE.')
            elif os.environ.get('PROMPT_VARIANT') == 'prof':
                _base_prompt = build_conv_prompt().replace(
                    'Output one line per corrected template',
                    'The profile line lists token positions (1-based) that take more '
                    'than one value across the messages of the same cluster, together '
                    'with up to four observed values; positions that are absent from '
                    'the profile never change.\n\n'
                    'Output one line per corrected template')
            elif os.environ.get('PROMPT_VARIANT') == 'evi2':
                _base_prompt = build_conv_prompt().replace(
                    'Output one line per corrected template',
                    'Each item shows up to three messages from the same cluster, '
                    'chosen to span the observed variation, followed by a hint that '
                    'lists token positions (1-based) taking more than one value, in '
                    'the form first..last(count). Keep the words that never change; '
                    'mask the ones that do.' + chr(10) + chr(10) +
                    'Output one line per corrected template')
            elif os.environ.get('PROMPT_VARIANT') == 'ver':
                _rules = build_conv_prompt().split('Output one line per')[0]
                _rules = _rules.split('Fix the ones that are wrong.')[0]
                _base_prompt = (
                    'Below are {n} log templates produced by an automatic '
                    'parser, each with one representative message from the '
                    'cluster it covers.' + chr(10) + chr(10) +
                    'Verify each template against its cluster:' + chr(10) +
                    '- every word of the template must occur in the messages;' + chr(10) +
                    '- every message of the cluster must be reproducible from the '
                    'template, so a word that differs between messages cannot stay '
                    'as a literal;' + chr(10) +
                    '- a word that is identical in all messages stays as written.'
                    + chr(10) + chr(10) +
                    'Correct only the templates that fail this check, following '
                    'the conventions below exactly:' + chr(10) + chr(10) +
                    _rules + chr(10) +
                    'Output one line per corrected template as "N: corrected '
                    'template".' + chr(10) +
                    'Include a line only if you changed it. No other text.' +
                    chr(10) + chr(10) + '{items}')
            elif os.environ.get('PROMPT_VARIANT') == 'cons':
                _base_prompt = build_conv_prompt().replace(
                    'Fix the ones that are wrong.',
                    'Fix the ones that are wrong.' + chr(10) +
                    'A word that differs between the messages of the same '
                    'cluster must be masked; a word that is identical in every '
                    'message stays as written.')
            elif os.environ.get('PROMPT_VARIANT') == 'conv':
                _base_prompt = build_conv_prompt()
            elif os.environ.get('PROMPT_VARIANT') == 'conv2':
                _base_prompt = PROMPT_CONV2
            elif os.environ.get('ONLY_CHANGED'):
                _base_prompt = PROMPT_ONLY
            else:
                _base_prompt = PROMPT
            _fs = int(os.environ.get('FEWSHOT', '0') or 0)
            if _fs > 0:
                from logprune.evaluate import read_gt as _rgt
                _gt = _rgt(ds)
                _grp_all = {}
                for _i, _t in enumerate(top):
                    _grp_all.setdefault(str(_t[0]), []).extend(_t[1])
                _blk, _used = _fewshot_block(_grp_all, msgs, _gt, _fs)
                _blk = _blk.replace('{', '{{').replace('}', '}}')
                json.dump(sorted(_used),
                          open('_fewshot_used_%s.json' % ds, 'w'))
                _base_prompt = (
                    'Here are %d labelled examples of correct templates for '
                    'this dataset system:' % _fs + chr(10) + chr(10) +
                    _blk + chr(10) + chr(10) + _base_prompt)
            p1 = _base_prompt.format(n=len(top), items=text)
            if os.environ.get('CTX_ALL') == '1':
                _all = sorted(str(t) for t in all_groups)
                _ctx = '%d. %s' % (0, '')
                _ctx = chr(10).join('%d. %s' % (i + 1, t[:TPL_CHARS])
                                 for i, t in enumerate(_all))
                p1 = ('All templates the parser produced for this dataset:'
                      + chr(10) + _ctx + chr(10) + chr(10) +
                      'Only the items below are shown with their original '
                      'messages; correct those, using the full list above as '
                      'context.' + chr(10) + chr(10) + p1)
            if os.environ.get('INDEP') == '1':
                p1 = ('Judge every item on its own merits, independently of '
                      'the other items in the list. Do not copy the style or '
                      'masking pattern of neighbouring items.' + chr(10) + chr(10) + p1)
            _n_ex = int(os.environ.get('ICL_EXAMPLES', '0'))
            if _n_ex > 0:
                try:
                    import json as _json
                    pool = _json.load(open(os.path.join(W, 'train_t5_bigfix.json'),
                                           encoding='utf-8'))
                    exs = [x for x in pool if x['dataset'] != ds][:_n_ex]
                    if exs:
                        p1 = ('Examples of correct fixes:\n'
                              + '\n'.join('template: %s\ncorrected: %s'
                                          % (x['template'][:180], x['fixed'][:180])
                                          for x in exs)
                              + '\n\n' + p1)
                except Exception:
                    pass
            usage_start = len(llm.USAGE_LOG)
            _vote = int(os.environ.get('VOTE', '1'))
            _need = int(os.environ.get('VOTE_NEED', str((_vote // 2) + 1)))
            _batch = int(os.environ.get('BATCH', '0'))
            proposals = []
            for _v in range(_vote):
                if _batch > 0:
                    got = {}
                    for _s in range(0, len(top), _batch):
                        chunk = top[_s:_s + _batch]
                        if _batch > 1:
                            t2 = '\n'.join(ITEM_TPL % (i + 1,
                                                       msgs[idx[0]][:MSG_CHARS],
                                                       tpl[:TPL_CHARS])
                                           for i, (tpl, idx) in enumerate(chunk))
                        else:
                            tpl, idx = chunk[0]
                            t2 = ITEM_TPL % (1, msgs[idx[0]][:MSG_CHARS],
                                             tpl[:TPL_CHARS])
                        _bp2 = _base_prompt if os.environ.get('PROMPT_VARIANT') else PROMPT
                        p2 = _bp2.format(n=len(chunk), items=t2)
                        r2 = one_call(p2, len(chunk))
                        if not r2:
                            continue
                        parsed = parse_numbered(r2, len(chunk))
                        for i, (tpl, idx) in enumerate(chunk):
                            cand = parsed.get(i)
                            if not cand or cand.strip() == tpl.strip():
                                continue
                            cand = cand.replace(WILDCARD + WILDCARD, WILDCARD)
                            got[tpl] = cand
                    proposals.append(got)
                    continue
                r1 = one_call(p1, len(top))
                if not r1:
                    continue
                got = {}
                parsed = parse_numbered(r1, len(top))
                for i, (tpl, idx) in enumerate(top):
                    cand = parsed.get(i)
                    if not cand or cand.strip() == tpl.strip():
                        continue
                    cand = cand.replace(WILDCARD + WILDCARD, WILDCARD)
                    got[tpl] = cand
                proposals.append(got)
            if proposals:
                from collections import Counter as _C
                tally = {}
                for got in proposals:
                    for tpl, cand in got.items():
                        tally.setdefault(tpl, []).append(cand)
                for tpl, cands in tally.items():
                    c, n = _C(cands).most_common(1)[0]
                    if n < _need:
                        continue
                    idx = next(i for t, i in top if t == tpl)
                    _mk = int(os.environ.get('MIN_OK_ROWS', '0') or 0)
                    if _mk > 0:
                        from logprune.verifier import verify as _vf
                        _rows = [msgs[j] for j in idx]
                        _need = min(len(_rows), _mk)
                        _hits = sum(1 for _r in _rows if _vf(c, _r).ok)
                        if _hits < _need:
                            continue
                    if os.environ.get('NORESTORE') == '1':
                        c = _fix_restores(c, tpl, [msgs[j] for j in idx])
                    if os.environ.get('RULES') == '1':
                        from logprune.rules_c0c5 import first_failure as _ff
                        _set = tuple(x.strip() for x in
                                     os.environ.get('RULESET', 'C0,C1,C2')
                                     .split(',') if x.strip())
                        _ok = _ff(tpl, c, [msgs[j] for j in idx], _set) == 'PASS'
                    else:
                        _ok = admit(c, tpl, [msgs[j] for j in idx], 0.9)[0]
                    if _ok:
                        m_big[tpl] = c
            call_usage = llm.USAGE_LOG[usage_start:]
            in_tok += sum(int(row.get('prompt', 0)) for row in call_usage)
            out_tok += sum(int(row.get('completion', 0))
                           for row in call_usage)


        if os.environ.get('REASK') == '1' and m_big:
            from logprune.repair import group_by_template as _gbt2
            from logprune.triage import suspect as _susp, build_prompt as _bp
            from logprune.verifier import canon_wildcards
            _grp = _gbt2(base)
            sus = []
            for tpl, idxs in _grp.items():
                cand = m_big.get(tpl)
                if not cand:
                    continue
                rows = [msgs[j] for j in idxs]
                why = _susp(tpl, cand, rows)
                if why:
                    sus.append((tpl, idxs, cand, why))
            sus = sus[:int(os.environ.get('REASK_MAX', '120'))]
            n_sus = len(sus)
            n_re = 0
            if sus:
                _p = _bp(sus, msgs)
                _us = len(llm.USAGE_LOG)
                _r = one_call(_p, n_sus)
                _cu = llm.USAGE_LOG[_us:]
                in_tok += sum(int(r.get('prompt', 0)) for r in _cu)
                out_tok += sum(int(r.get('completion', 0)) for r in _cu)
                if _r:
                    _got = parse_numbered(_r, n_sus)
                    for _i, (tpl, idxs, cand, why) in enumerate(sus):
                        new = _got.get(_i)
                        if not new:
                            continue
                        new = canon_wildcards(str(new))
                        if not new or new.strip() == str(cand).strip():
                            continue
                        rows = [msgs[j] for j in idxs]
                        ls = [x for x in new.replace(WILDCARD, '\x00')
                              .split('\x00') if x.strip()]
                        if not all(any(l in rr for rr in rows) for l in ls):
                            continue
                        m_big[tpl] = new
                        n_re += 1
            print('    [triage] 可疑 %d 簇，重问后更新 %d' % (n_sus, n_re))

        if os.environ.get('BADMODE') == '1' and m_big:
            _n_clu = 0
            _n_bad = 0
            for _tpl, _idx in top:
                _c = m_big.get(_tpl)
                if not _c:
                    continue
                _n_clu += 1
                _b, _cc = str(_tpl).split(), str(_c).split()
                if len(_b) != len(_cc):
                    continue
                _rt = [msgs[j].split() for j in _idx
                       if len(msgs[j].split()) == len(_b)]
                for _k, (_x, _y) in enumerate(zip(_b, _cc)):
                    if _x == WILDCARD and _y != WILDCARD:
                        if len({t[_k] for t in _rt}) > 1:
                            _n_bad += 1
                            break
            _ratio = _n_bad / max(_n_clu, 1)
            _th = float(os.environ.get('BADMODE_TH', '0.12'))
            _min_clu = int(os.environ.get('BADMODE_MIN_CLU', '50'))
            if _ratio >= _th and _n_clu >= _min_clu:
                _fixed = 0
                for _tpl in list(m_big.keys()):
                    _idx = next(x for t, x in top if t == _tpl)
                    _c = _fix_restores(m_big[_tpl], _tpl,
                                       [msgs[j] for j in _idx])
                    if _c != m_big[_tpl]:
                        m_big[_tpl] = _c
                        _fixed += 1
                print('    [badmode] 还原比例 %.1f%% ≥ %.0f%%（簇 %d），修复 %d 个候选'
                      % (100 * _ratio, 100 * _th, _n_clu, _fixed), flush=True)
            else:
                print('    [badmode] 还原比例 %.1f%% 未达条件（簇 %d），不干预'
                      % (100 * _ratio, _n_clu), flush=True)

        if os.environ.get('SELF_ICL') == '1' and top:
            from logprune.verifier import verify as _vf2
            from logprune.verifier import canon_wildcards as _cw
            _acc, _sus = [], []
            for _tpl, _idx in top:
                _rows = [msgs[j] for j in _idx]
                _c = m_big.get(_tpl)
                if not _c:
                    _sus.append((_tpl, _idx, None))
                    continue
                _hit = sum(1 for _r in _rows if _vf2(_c, _r).ok)
                _cov = _hit / max(len(_rows), 1)
                if _cov >= 1.0:
                    _acc.append((_tpl, _idx, _c))
                elif _cov < 0.9:
                    _sus.append((_tpl, _idx, _c))
            _sus = _sus[:int(os.environ.get('SELF_ICL_MAX', '80'))]
            if _acc and _sus:
                _acc.sort(key=lambda x: -len(x[1]))
                _demos = []
                for _t, _i, _c in _acc[:8]:
                    _demos.append('  message  : %s' % msgs[_i[0]][:200] + chr(10) +
                                  '  template : %s' % _c[:200])
                _items = []
                for _k, (_t, _i, _c) in enumerate(_sus):
                    _items.append('%d.' % (_k + 1) + chr(10) +
                                  '   messages : %s' % ' || '.join(
                                      msgs[j][:180] for j in _i[:3]) + chr(10) +
                                  '   template : %s' % str(_c or _t)[:200])
                _pp = SELFICL_PROMPT.format(demos=chr(10).join(_demos),
                                            items=chr(10).join(_items))
                _us2 = len(llm.USAGE_LOG)
                _r2 = one_call(_pp, len(_sus))
                _cu2 = llm.USAGE_LOG[_us2:]
                in_tok += sum(int(x.get('prompt', 0)) for x in _cu2)
                out_tok += sum(int(x.get('completion', 0)) for x in _cu2)
                _n2 = 0
                if _r2:
                    _got2 = parse_numbered(_r2, len(_sus))
                    for _k, (_t, _i, _c) in enumerate(_sus):
                        _new = _got2.get(_k)
                        if not _new:
                            continue
                        _new = _cw(str(_new))
                        _rows = [msgs[j] for j in _i]
                        _ls = [x for x in _new.replace(WILDCARD, '\x00')
                               .split('\x00') if x.strip()]
                        if not all(any(l in r for r in _rows) for l in _ls):
                            continue
                        _cov2 = sum(1 for _r in _rows if _vf2(_new, _r).ok) / max(len(_rows), 1)
                        _cov1 = sum(1 for _r in _rows if _c and _vf2(_c, _r).ok) / max(len(_rows), 1)
                        if _cov2 >= max(_cov1, 0.9):
                            m_big[_t] = _new
                            _n2 += 1
                print('    [self-icl] 示范 %d，重问 %d，采纳 %d'
                      % (len(_demos), len(_sus), _n2), flush=True)

        if os.environ.get('DUMP_CANDS') == '1':
            os.makedirs('_pool', exist_ok=True)
            json.dump({'dataset': ds,
                       'base': [str(t) for t in after],
                       'contents': msgs,
                       'cands': {str(k): str(v) for k, v in m_big.items()}},
                      open(os.path.join('_pool', ds + '.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False)

        if os.environ.get('AUDIT') == '1':

            from logprune.audit import audit_candidate
            from logprune.repair import group_by_template as _gbt_a
            _ap = os.path.join(W, '_audit_%s.jsonl'
                               % os.environ.get('PRED_DIR', 'run'))
            _n_audit = 0
            for tpl, idxs in _gbt_a(after).items():
                cand = m_big.get(str(tpl))
                if not cand:
                    continue
                rec = audit_candidate(cand, tpl, [msgs[j] for j in idxs]).to_dict()
                rec['dataset'] = ds
                with open(_ap, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                _n_audit += 1
            if _n_audit:
                print('    [audit] 候选 %d 条已记入 %s（只读）'
                      % (_n_audit, os.path.basename(_ap)))

        after = repair_apply(after, m_big)

        if os.environ.get('PAREN_MERGE') == '1':
            from logprune.paren_merge import merge_paren as _mp2
            from logprune.repair import group_by_template as _gbt5
            _n_pm = 0
            for _t5, _i5 in _gbt5(after).items():
                _new5 = _mp2(_t5, [msgs[j] for j in _i5])
                if _new5 != str(_t5):
                    _n_pm += 1
                    for j in _i5:
                        after[j] = _new5
            if _n_pm:
                print('    [paren] 合并 %d 个簇的括号段' % _n_pm, flush=True)

        if os.environ.get('POST_REPAIR') == '1':
            import re as _re6
            from logprune.grouping import rebuild_template as _rb6
            from logprune.repair import group_by_template as _gbt6
            _n6 = 0
            for _t6, _i6 in _gbt6(after).items():
                _rows6 = [msgs[j] for j in _i6]
                _rx6 = _re6.compile('^' + _re6.escape(str(_t6)).replace(
                    _re6.escape('<*>'), r'\S+') + '$')
                _hit6 = sum(1 for x in _rows6 if _rx6.match(str(x)))
                if _hit6 >= 0.5 * len(_rows6):
                    continue
                _t6b = _rb6(_rows6, _rex3(ds)) if '_rex3' in dir() else _rb6(_rows6, build_rex(ds))
                if not _t6b:
                    continue
                _t6b = _re6.sub(r'\([^()]*\)', '( <*> )', _t6b)
                if _t6b != str(_t6):
                    _n6 += 1
                    for j in _i6:
                        after[j] = _t6b
            if _n6:
                print('    [repair] 重建 %d 个不可回放簇' % _n6, flush=True)


        if os.environ.get('LOOP_SPLIT') == '1' and m_big:
            from logprune.repair import group_by_template as _gbt3
            from logprune.verifier import verify as _vf3
            from logprune.grouping import rebuild_template as _rb3
            from templates import build_rex as _rex3
            _grp3 = _gbt3(base)
            _n_grp = _n_row = 0
            _LOOP_GROUPS = []
            for _tpl, _idxs in _grp3.items():
                _c = m_big.get(_tpl)
                if not _c:
                    continue
                _rows = [msgs[j] for j in _idxs]
                _ok = [k for k, _r in enumerate(_rows) if _vf3(_c, _r).ok]
                _bad = [k for k in range(len(_rows)) if k not in _ok]
                _cov3 = len(_ok) / max(len(_rows), 1)
                if len(_bad) < int(os.environ.get('LOOP_MIN_BAD', '5')) or _cov3 < 0.5:
                    continue
                _sub = [_rows[k] for k in _bad]
                _t2 = _rb3(_sub, _rex3(ds))
                if _t2 is None:
                    continue
                _n_grp += 1
                _n_row += len(_bad)
                _LOOP_GROUPS.append((_t2, _sub, [_idxs[k] for k in _bad]))
                for k in _bad:
                    after[_idxs[k]] = _t2
            if _n_grp:
                print('    [loop] 重聚类 %d 组 / %d 行' % (_n_grp, _n_row), flush=True)
                if os.environ.get('LOOP_LLM') == '1' and _LOOP_GROUPS:
                    from logprune.verifier import verify as _vf4
                    _items4 = []
                    for _i4, (_t, _sub, _rid) in enumerate(_LOOP_GROUPS[:60]):
                        _items4.append('%d.' % (_i4 + 1) + chr(10) +
                                       '   messages : %s' % ' || '.join(
                                           x[:160] for x in _sub[:3]) + chr(10) +
                                       '   template : %s' % str(_t)[:160])
                    _p4 = ('The templates below cover only part of a log cluster. '
                           'Rewrite each so that it matches the given messages.' +
                           chr(10) + chr(10) + chr(10).join(_items4) + chr(10) +
                           'Output "N: corrected template" per changed item.')
                    _us4 = len(llm.USAGE_LOG)
                    _r4 = one_call(_p4, min(len(_LOOP_GROUPS), 60))
                    _cu4 = llm.USAGE_LOG[_us4:]
                    in_tok += sum(int(x.get('prompt', 0)) for x in _cu4)
                    out_tok += sum(int(x.get('completion', 0)) for x in _cu4)
                    _n4 = 0
                    if _r4:
                        _g4 = parse_numbered(_r4, min(len(_LOOP_GROUPS), 60))
                        for _i4, (_t, _sub, _rid) in enumerate(_LOOP_GROUPS[:60]):
                            _new4 = _g4.get(_i4)
                            if not _new4:
                                continue
                            _new4 = str(_new4).strip()
                            _ls4 = [x for x in _new4.replace('<*>', '\x00')
                                    .split('\x00') if x.strip()]
                            if not all(any(l in r for r in _sub) for l in _ls4):
                                continue
                            if sum(1 for r in _sub if _vf4(_new4, r).ok) < len(_sub):
                                continue
                            for j in _rid:
                                after[j] = _new4
                            _n4 += 1
                    print('    [loop-llm] 改写 %d / %d 组' % (_n4, min(len(_LOOP_GROUPS), 60)),
                          flush=True)

        if os.environ.get('CACHE') == '1' and _cache is not None:
            for _tpl, _idx in _cache_all:
                _cache.insert(_tpl, str(after[_idx[0]]))
            _cache.save()
            print('    [cache] 写回后共 %d 条模板' % len(_cache), flush=True)


        if os.environ.get('GATE_MODE') == 'policy':
            from logprune.policy import check_candidate
            from logprune.repair import group_by_template as _gbt
            grp = _gbt(base)
            n_acc = n_split = n_rep = 0
            for tpl, idxs in grp.items():
                cand = m_big.get(tpl)
                if not cand:
                    continue
                rows = [msgs[j] for j in idxs]
                d = check_candidate(cand, rows)
                if os.environ.get('AUDIT') == '1':

                    if d.action == 'ACCEPT':
                        n_acc += 1
                    elif d.action == 'SPLIT':
                        n_split += 1
                    else:
                        n_rep += 1
                    continue
                if d.action == 'ACCEPT':
                    n_acc += 1
                elif d.action == 'SPLIT':
                    n_split += 1
                    bad = set(d.failed_rows)
                    for pos, j in enumerate(idxs):
                        if pos not in bad:
                            after[j] = d.template
                elif os.environ.get('POLICY_NOREPAIR') == '1':

                    n_rep += 1
                    for j in idxs:
                        after[j] = d.template
                else:
                    n_rep += 1
                    for j in idxs:
                        after[j] = tpl
            print('    [policy] ACCEPT %d | SPLIT %d | REPAIR %d'
                  % (n_acc, n_split, n_rep), flush=True)

        if os.environ.get('OPS'):
            from logprune.pp_ops import apply_ops
            from logprune.repair import group_by_template as _gbt2
            _n = 0
            for _tpl, _idxs in _gbt2(after).items():
                _rows = [msgs[j] for j in _idxs]
                _new = apply_ops(_tpl, _rows, os.environ['OPS'])
                if _new != _tpl:
                    _n += 1
                    for j in _idxs:
                        after[j] = _new
            print('    [ops] %s 改动 %d 个簇' % (os.environ['OPS'], _n),
                  flush=True)

        ro = {}
        for t, m in zip(after, msgs):
            ro.setdefault(str(t), []).append(str(m))
        after = PP.run(after, ro, {'collapse': True, 'legacy': True})

        json.dump({'dataset': ds, 'templates': after, 'contents': msgs},
                  open(os.path.join(OUTDIR, ds + '.json'), 'w',
                       encoding='utf-8'), ensure_ascii=False)
        meta.append({'ds': ds, 'gate_enabled': gate_records is not None,
                     'gate_candidates': len(candidates),
                     'gate_selected': gate_selected,
                     'gate_skipped': len(candidates) - gate_selected,
                     't5_attempted': len(ordered), 'small': len(m_s),
                     'unresolved': len(cand_top), 'big_selected': len(top),
                     'big_selected_rows': sum(len(idx) for _tpl, idx in top),
                     'prompt_char_budget': BIG_PROMPT_CHAR_BUDGET,
                     'big': len(m_big), 'in_tok': in_tok, 'out_tok': out_tok,
                     'local_s': round(local_s, 1)})
        print('  %-12s %6d %7d %7d %7d %9d %9d %8.1f'
              % (ds, len(ordered), len(m_s), len(cand_top), len(m_big),
                 in_tok, out_tok, local_s), flush=True)

    json.dump(meta, open(META, 'w', encoding='utf-8'), ensure_ascii=False)
    print('\n  合计：输入 %d tokens，输出 %d tokens，本地 %.0f 秒'
          % (sum(m['in_tok'] for m in meta), sum(m['out_tok'] for m in meta),
             sum(m['local_s'] for m in meta)))


if __name__ == '__main__':
    main()
    try:
        out = os.environ.get('USAGE_OUT', '_usage.jsonl')
        path = os.path.join(W, out if out.endswith('.jsonl') else out + '.jsonl')
        llm.dump_usage(path)
        agg = llm.usage_summary()
        print()
        print('  %-12s %6s %10s %11s %10s %10s %9s'
              % ('数据集', '调用', '输入tok', '输出tok', '推理tok', '缓存tok', '耗时s'))
        print('  ' + '-' * 74)
        tp = tc = tr = tk = 0
        ts = 0.0
        for ds in sorted(agg):
            a = agg[ds]
            print('  %-12s %6d %10d %11d %10d %10d %9.1f'
                  % (ds, a['calls'], a['prompt'], a['completion'],
                     a['reasoning'], a['cached'], a['seconds']))
            tp += a['prompt']; tc += a['completion']
            tr += a['reasoning']; tk += a['cached']; ts += a['seconds']
        print('  ' + '-' * 74)
        print('  %-12s %6d %10d %11d %10d %10d %9.1f'
              % ('合计', sum(a['calls'] for a in agg.values()), tp, tc, tr, tk, ts))
        print()
        print('  明细已写入 %s' % path)
        try:
            from logprune.gate import dump_stats
            dump_stats()
        except Exception:
            pass
    except Exception as _e:
        print('用量写入失败:', _e)
