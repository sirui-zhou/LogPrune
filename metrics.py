import os
import sys
import argparse
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO

import pandas as pd

HERE = os.path.abspath(__file__)
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, 'benchmark'))
sys.path.insert(0, os.path.join(BASE, 'benchmark', 'logparser', 'logparser-main', 'logparser'))

import templates as R
from evaluation.utils.GA_calculator import get_accuracy
from evaluation.utils.PA_calculator import calculate_parsing_accuracy
from evaluation.utils.template_level_analysis import evaluate_template_level

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

GT_ROOT = os.environ.get('LOGPRUNE_GT', os.path.join(os.path.dirname(HERE), 'gt'))
DATASETS = ['Apache', 'HPC', 'Hadoop', 'HealthApp', 'Linux', 'Mac', 'OpenStack', 'Zookeeper']

ARMS = {
    'warm': os.path.join(BASE, 'result',
                         'result_DualParser_sub20000_32_3_deepseek-flash_t5llm'),
    'cold': os.path.join(BASE, 'result',
                         'result_DualParser_sub20000_cold_32_3_deepseek-flash_t5llm_coldstart'),
}


ARM_SUFFIX = {'warm': '', 'cold': '_cold'}


def as_df(templates):
    n = len(templates)
    return pd.DataFrame({'LineId': range(n), 'Content': [''] * n,
                         'EventTemplate': templates})


def quiet(fn, *a, **k):
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        return fn(*a, **k)


def norm_pp(seq):
    seen = {}
    out = []
    for t in seq:
        v = seen.get(t)
        if v is None:
            v = R.pp_fixed(t)
            seen[t] = v
        out.append(v)
    return out


def norm_official(seq):
    seen = {}
    out = []
    for t in seq:
        v = seen.get(t)
        if v is None:
            v = R.pp_official(t)
            seen[t] = v
        out.append(v)
    return out


def read_gt(ds):
    p = os.path.join(GT_ROOT, ds, f'{ds}_sub20000.log_structured.csv')
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p, dtype=str, encoding='utf-8', encoding_errors='replace')
    return [str(x) for x in df['EventTemplate'].fillna('')]


def read_pred(arm_dir, ds, suffix=''):
    p = os.path.join(arm_dir, f'{ds}_sub20000{suffix}.log_structured.csv')
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p, dtype=str, encoding='utf-8', encoding_errors='replace')
    return [str(x) for x in df['EventTemplate'].fillna('')]


def score(ds, gt, pred):
    out = {}
    gt_df = as_df(gt)
    for tag, pr in (('raw', pred), ('official', norm_official(pred)),
                    ('pp', norm_pp(pred))):
        pred_df = as_df(pr)
        pa = quiet(calculate_parsing_accuracy, gt_df, pred_df)
        _, _, fta, pta, rta = quiet(evaluate_template_level, ds, gt_df, pred_df)
        ga, fga = quiet(get_accuracy, pd.Series(gt), pd.Series(pr))
        out[tag] = dict(GA=ga, FGA=fga, PA=pa, FTA=fta, PTA=pta, RTA=rta,
                        n_clusters=len(set(pr)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='*', default=['warm', 'cold'])
    ap.add_argument('--datasets', nargs='*', default=DATASETS)
    a = ap.parse_args()

    rows = []
    for arm in a.arms:
        arm_dir = ARMS[arm]
        print('=' * 112)
        print(f'臂 = {arm}   {arm_dir}')
        print('=' * 112)
        if not os.path.isdir(arm_dir):
            print('  目录不存在，跳过。')
            continue
        print(f'  {"数据集":<11}{"口径":<9}{"GA":>8}{"FGA":>8}{"PA":>8}{"FTA":>8}'
              f'{"簇数":>7}   {"真值模板":>8}{"行数":>8}')
        print('  ' + '-' * 100)
        for ds in a.datasets:
            gt = read_gt(ds)
            pred = read_pred(arm_dir, ds, ARM_SUFFIX.get(arm, ''))
            if gt is None or pred is None:
                print(f'  {ds:<11}跳过（缺文件）')
                continue
            if len(pred) != len(gt):
                print(f'  {ds:<11}⚠ 行数不一致 pred={len(pred)} gt={len(gt)}，本格作废')
                continue
            sc = score(ds, gt, pred)
            for tag in ('raw', 'official', 'pp'):
                s = sc[tag]
                print(f'  {ds:<11}{tag:<9}{s["GA"]:>8.3f}{s["FGA"]:>8.3f}'
                      f'{s["PA"]:>8.3f}{s["FTA"]:>8.3f}{s["n_clusters"]:>7}'
                      f'{len(set(gt)):>8}{len(gt):>9}')
                rows.append(dict(arm=arm, dataset=ds, convention=tag, n_rows=len(gt),
                                 n_gt_templates=len(set(gt)), **s))
        print()

    if not rows:
        print('没有可算的数据。')
        return
    df = pd.DataFrame(rows)
    out = os.path.join(HERE, 'norm_v2', '_dualparser_metrics.csv')
    df.to_csv(out, index=False, encoding='utf-8-sig')

    print('=' * 112)
    print('平均（只统计两臂都有的数据集，保证可比）')
    print('=' * 112)
    piv = df.pivot_table(index=['arm', 'convention'], columns='dataset',
                         values='PA', aggfunc='first')
    for (arm, conv), r in piv.iterrows():
        print(f'  {arm:<6}{conv:<5}PA 平均 = {r.mean():.3f}   （{r.notna().sum()} 个数据集）')
    print(f'\n明细 -> {out}')


if __name__ == '__main__':
    main()
