from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Sequence

_DEPS_PATH = os.environ.get('VRPARSER_DEPS', '')
_WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

for _p in (_DEPS_PATH, os.path.join(_DEPS_PATH, 'temp'),
           os.path.join(_DEPS_PATH, 'benchmark'), _WORKSPACE):
    if _p and _p not in sys.path:
        sys.path.append(_p)

VENDOR = os.path.join(_WORKSPACE, 'pdr', 'vendor')
if os.path.isdir(VENDOR) and VENDOR not in sys.path:
    sys.path.append(VENDOR)

METRICS = ('GA', 'FGA', 'PA', 'FTA', 'PTA', 'RTA')
FOUR = ('GA', 'FGA', 'PA', 'FTA')


def _metrics_module():
    import metrics as m
    return m


def read_gt(dataset: str) -> List[str]:
    return _metrics_module().read_gt(dataset)


def score(dataset: str, gt: Optional[Sequence[str]] = None,
          predictions: Optional[Sequence[str]] = None,
          ruler: str = 'official') -> Dict[str, float]:
    m = _metrics_module()
    gt = gt if gt is not None else m.read_gt(dataset)
    out = m.score(dataset, gt, [str(x) for x in (predictions or [])])
    return {k: float(v) for k, v in out[ruler].items()}


def score_all(dataset: str, predictions: Sequence[str]) -> Dict[str, Dict[str, float]]:
    m = _metrics_module()
    gt = m.read_gt(dataset)
    return m.score(dataset, gt, [str(x) for x in predictions])


def score4(dataset: str, predictions: Sequence[str],
           gt: Optional[Sequence[str]] = None,
           ruler: str = 'official') -> Dict[str, float]:
    out = score(dataset, gt=gt, predictions=predictions, ruler=ruler)
    return {k: out[k] for k in FOUR}


def macro(rows: Sequence[Dict[str, float]], keys: Sequence[str] = METRICS) -> Dict[str, float]:
    if not rows:
        return {k: 0.0 for k in keys}
    return {k: sum(r.get(k, 0.0) for r in rows) / len(rows) for k in keys}


def weighted(rows: Sequence[Dict[str, float]], sizes: Sequence[int],
             keys: Sequence[str] = METRICS) -> Dict[str, float]:
    total = sum(sizes)
    if not total:
        return {k: 0.0 for k in keys}
    return {k: sum(r.get(k, 0.0) * n for r, n in zip(rows, sizes)) / total
            for k in keys}
