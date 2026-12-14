from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence


FEATURE_NAMES = (
    'log_cluster_size', 'log_template_chars', 'template_tokens',
    'wildcard_count', 'literal_ratio', 'log_mean_message_chars',
    'message_length_cv', 'mean_message_tokens', 'message_token_cv',
    'token_count_consistency', 'template_exact_ratio',
    'literal_position_instability', 'varying_position_ratio',
    'mean_position_entropy',
)
MODEL_VERSION = 1


def _coefficient_of_variation(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    if mean == 0:
        return 0.0
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance) / abs(mean)


def cluster_features(template: str, rows: Sequence[str]) -> List[float]:
    template = str(template)
    rows = [str(row) for row in rows]
    template_tokens = template.split()
    row_tokens = [row.split() for row in rows]
    n_rows = len(rows)
    n_tokens = len(template_tokens)
    wildcard_count = template_tokens.count('<*>')
    message_lengths = [len(row) for row in rows]
    token_lengths = [len(tokens) for tokens in row_tokens]
    aligned_rows = [tokens for tokens in row_tokens if len(tokens) == n_tokens]

    unstable_literals = 0
    literal_positions = 0
    varying_positions = 0
    entropies = []
    if aligned_rows and n_tokens:
        for position, token in enumerate(template_tokens):
            values: Dict[str, int] = {}
            for row in aligned_rows:
                value = row[position]
                values[value] = values.get(value, 0) + 1
            unique_count = len(values)
            if unique_count > 1:
                varying_positions += 1
            if token != '<*>':
                literal_positions += 1
                if unique_count > 1:
                    unstable_literals += 1
            entropy = -sum(
                (count / len(aligned_rows)) *
                math.log(count / len(aligned_rows), 2)
                for count in values.values()
            )
            entropies.append(entropy)

    mean_message_chars = (
        sum(message_lengths) / n_rows if n_rows else 0.0
    )
    mean_tokens = sum(token_lengths) / n_rows if n_rows else 0.0
    return [
        math.log1p(n_rows),
        math.log1p(len(template)),
        float(n_tokens),
        float(wildcard_count),
        (n_tokens - wildcard_count) / max(n_tokens, 1),
        math.log1p(mean_message_chars),
        _coefficient_of_variation(message_lengths),
        mean_tokens,
        _coefficient_of_variation(token_lengths),
        sum(length == n_tokens for length in token_lengths) / max(n_rows, 1),
        sum(row == template for row in rows) / max(n_rows, 1),
        unstable_literals / max(literal_positions, 1),
        varying_positions / max(n_tokens, 1),
        sum(entropies) / max(len(entropies), 1),
    ]


@dataclass(frozen=True)
class SmallModelGate:

    mean: Sequence[float]
    scale: Sequence[float]
    coefficients: Sequence[float]
    intercept: float
    threshold: float = 0.5

    def __post_init__(self) -> None:
        width = len(FEATURE_NAMES)
        if any(len(values) != width for values in
               (self.mean, self.scale, self.coefficients)):
            raise ValueError('small-model gate has an incompatible feature width')
        if any(value <= 0 for value in self.scale):
            raise ValueError('small-model gate scales must be positive')
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError('small-model gate threshold must be between 0 and 1')

    def score(self, features: Sequence[float]) -> float:
        if len(features) != len(FEATURE_NAMES):
            raise ValueError('unexpected small-model gate feature width')
        z = self.intercept + sum(
            weight * (float(value) - center) / scale
            for value, center, scale, weight in zip(
                features, self.mean, self.scale, self.coefficients)
        )
        z = max(-40.0, min(40.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def select(self, features: Sequence[float]) -> bool:
        return self.score(features) >= self.threshold

    def save(self, path: str) -> None:
        payload = {
            'version': MODEL_VERSION,
            'feature_names': list(FEATURE_NAMES),
            'mean': list(self.mean),
            'scale': list(self.scale),
            'coefficients': list(self.coefficients),
            'intercept': self.intercept,
            'threshold': self.threshold,
        }
        with open(path, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> 'SmallModelGate':
        with open(path, encoding='utf-8') as stream:
            payload = json.load(stream)
        if payload.get('version') != MODEL_VERSION:
            raise ValueError('unsupported small-model gate version')
        if payload.get('feature_names') != list(FEATURE_NAMES):
            raise ValueError('small-model gate feature definition mismatch')
        return cls(
            mean=payload['mean'],
            scale=payload['scale'],
            coefficients=payload['coefficients'],
            intercept=float(payload['intercept']),
            threshold=float(payload['threshold']),
        )


def fit_gate(records: Sequence[dict], threshold: float = 0.5) -> SmallModelGate:
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    if not records:
        raise ValueError('cannot fit small-model gate without records')
    X = np.asarray([record['features'] for record in records], dtype=float)
    y = np.asarray([int(record['label']) for record in records], dtype=int)
    if X.ndim != 2 or X.shape[1] != len(FEATURE_NAMES):
        raise ValueError('training records have an incompatible feature width')
    if len(set(y.tolist())) < 2:
        raise ValueError('training labels must contain both classes')
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale == 0] = 1.0
    model = LogisticRegression(max_iter=1000, class_weight='balanced')
    model.fit((X - mean) / scale, y)
    return SmallModelGate(
        mean=mean.tolist(),
        scale=scale.tolist(),
        coefficients=model.coef_[0].tolist(),
        intercept=float(model.intercept_[0]),
        threshold=threshold,
    )
