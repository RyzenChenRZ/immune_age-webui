"""Exact Shapley values for a small feature set.

For ten features there are only 2**10 = 1024 coalitions, so we can compute exact
Shapley values by enumerating all subsets instead of sampling.  This makes the
explanation deterministic and additive, and removes the need for the heavy
``shap``/numba runtime dependency.

The baseline is a reference profile (the training median).  For a request ``x``,
feature i's contribution is the average marginal effect of adding feature i
across all subsets, with absent features set to the reference profile.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ShapleyResult:
    values: np.ndarray
    base_value: float


class ExactShapleyExplainer:
    def __init__(self, model, background: np.ndarray, feature_names: list[str]):
        self.model = model
        self.feature_names = list(feature_names)
        self.background = np.asarray(background, dtype=float)
        if self.background.shape != (len(self.feature_names),):
            raise ValueError("background shape does not match feature names")
        self.n_features = len(self.feature_names)
        if self.n_features > 14:
            raise ValueError("Exact Shapley is only practical for <=14 features")

        self.masks = np.asarray(
            list(itertools.product((0, 1), repeat=self.n_features)), dtype=bool
        )
        self._index = {tuple(mask): i for i, mask in enumerate(self.masks)}
        self._without: list[np.ndarray] = []
        self._with: list[np.ndarray] = []
        self._weights: list[np.ndarray] = []
        factorial = math.factorial

        for feature in range(self.n_features):
            without_idx: list[int] = []
            with_idx: list[int] = []
            weights: list[float] = []
            for row, mask in enumerate(self.masks):
                if mask[feature]:
                    continue
                size = int(mask.sum())
                with_mask = mask.copy()
                with_mask[feature] = True
                without_idx.append(row)
                with_idx.append(self._index[tuple(with_mask)])
                weights.append(
                    factorial(size) * factorial(self.n_features - size - 1) / factorial(self.n_features)
                )
            self._without.append(np.asarray(without_idx, dtype=int))
            self._with.append(np.asarray(with_idx, dtype=int))
            self._weights.append(np.asarray(weights, dtype=float))

        self.base_value = float(self._predict(self.background.reshape(1, -1))[0])

    def _predict(self, rows: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(rows, columns=self.feature_names)
        return np.asarray(self.model.predict(frame)).ravel()

    def explain(self, row: np.ndarray | pd.Series | pd.DataFrame) -> ShapleyResult:
        if isinstance(row, pd.DataFrame):
            vector = row.iloc[0].to_numpy(dtype=float)
        elif isinstance(row, pd.Series):
            vector = row.to_numpy(dtype=float)
        else:
            vector = np.asarray(row, dtype=float).ravel()
        if vector.shape != (self.n_features,):
            raise ValueError("row shape does not match feature names")

        coalitions = np.where(self.masks, vector, self.background)
        predictions = self._predict(coalitions)
        values = np.zeros(self.n_features, dtype=float)
        for feature in range(self.n_features):
            values[feature] = float(
                np.sum(
                    self._weights[feature]
                    * (predictions[self._with[feature]] - predictions[self._without[feature]])
                )
            )
        return ShapleyResult(values=values, base_value=self.base_value)

    def explain_many(self, frame: pd.DataFrame) -> np.ndarray:
        values = np.zeros((len(frame), self.n_features), dtype=float)
        for row_index, (_, row) in enumerate(frame.iterrows()):
            values[row_index] = self.explain(row).values
        return values
