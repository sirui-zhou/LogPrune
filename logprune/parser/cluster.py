from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

WILDCARD = '<*>'
_REPO = os.path.abspath(os.path.dirname(__file__))
while _REPO and not os.path.isdir(os.path.join(_REPO, 'pdr')):
    _parent = os.path.dirname(_REPO)
    if _parent == _REPO:
        break
    _REPO = _parent
DEFAULT_DRAIN_DIR = os.path.join(_REPO, 'pdr', 'results', 'drain2')


@dataclass
class Cluster:

    cid: str
    template: str
    row_ids: List[int] = field(default_factory=list)
    contents: List[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.contents)


@dataclass
class ParseInput:

    dataset: str
    row_ids: List[str]
    contents: List[str]
    templates: List[str]
    clusters: Dict[str, Cluster]

    @property
    def n(self) -> int:
        return len(self.contents)

    def cluster_sizes(self) -> Dict[str, int]:
        return {cid: c.size for cid, c in self.clusters.items()}


def load_drain(dataset: str, base_dir: Optional[str] = None,
               sort_by_line_id: bool = True) -> ParseInput:
    base = (base_dir or os.environ.get('DRAIN_DIR')
            or DEFAULT_DRAIN_DIR)
    path = os.path.join(base, dataset, '%s_sub20000.log_structured.csv' % dataset)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if sort_by_line_id and 'LineId' in df.columns:
        df = df.iloc[df['LineId'].astype(int).argsort()].reset_index(drop=True)

    clusters: Dict[str, Cluster] = {}
    for i, (eid, content, tpl) in enumerate(
            zip(df['EventId'], df['Content'], df['EventTemplate'])):
        c = clusters.get(eid)
        if c is None:
            c = Cluster(cid=str(eid), template=str(tpl))
            clusters[eid] = c
        c.row_ids.append(i)
        c.contents.append(str(content))

    return ParseInput(
        dataset=dataset,
        row_ids=[str(x) for x in df['LineId']] if 'LineId' in df.columns
        else [str(i) for i in range(len(df))],
        contents=[str(x) for x in df['Content']],
        templates=[str(x) for x in df['EventTemplate']],
        clusters=clusters,
    )


def assign(inp: ParseInput, templates_by_cluster: Dict[str, str]) -> List[str]:
    out = list(inp.templates)
    for i, (eid, tpl) in enumerate(zip(_event_ids(inp), inp.templates)):
        out[i] = templates_by_cluster.get(eid, tpl)
    return out


def _event_ids(inp: ParseInput) -> List[str]:
    ids = [''] * inp.n
    for cid, c in inp.clusters.items():
        for i in c.row_ids:
            ids[i] = cid
    return ids


def rows_of(inp: ParseInput) -> Dict[str, List[str]]:
    return {cid: list(c.contents) for cid, c in inp.clusters.items()}


def event_ids(inp: ParseInput) -> List[str]:
    return _event_ids(inp)
