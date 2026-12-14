from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from logprune.verifier.normalize import (NormalizeConfig, normalize_templates, WILDCARD)


class DrainPlus:

    def __init__(self, dataset: str, templates: Sequence[str],
                 rows_of: Dict[str, List[str]],
                 config: Optional[NormalizeConfig] = None) -> None:
        self.dataset = dataset
        self.raw = [str(t) for t in templates]
        self.rows_of = rows_of
        self.config = config or NormalizeConfig(restore_affix=True,
                                                legacy_post=True)
        self._table: Optional[Dict[str, str]] = None

    def _build(self) -> Dict[str, str]:
        uniq = {}
        for t in self.raw:
            uniq.setdefault(str(t), str(t))
        rows = {k: list(v) for k, v in self.rows_of.items()}
        return normalize_templates(uniq, rows, self.config)

    @property
    def table(self) -> Dict[str, str]:
        if self._table is None:
            self._table = self._build()
        return self._table

    def parse(self) -> List[str]:
        tab = self.table
        return [tab[t] for t in self.raw]


def rows_of_templates(msgs: Sequence[str], templates: Sequence[str]
                      ) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for m, t in zip(msgs, templates):
        out.setdefault(str(t), []).append(str(m))
    return out
