from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..data import to_csr


class CandidateGenerator(ABC):
    """Scores every item for a batch of users given their visible history."""

    name: str = "base"

    def fit(self, history: pd.DataFrame, n_users: int, n_items: int) -> "CandidateGenerator":
        self.n_users, self.n_items = n_users, n_items
        self.seen: sp.csr_matrix = to_csr(history, n_users, n_items)
        self._fit(history)
        return self

    def refresh(self, history: pd.DataFrame, n_users: int, n_items: int) -> "CandidateGenerator":
        """Make the model aware of a longer history. Cheap models simply refit;
        expensive ones (SASRec) override this to reuse trained weights."""
        return self.fit(history, n_users, n_items)

    @abstractmethod
    def _fit(self, history: pd.DataFrame) -> None: ...

    @abstractmethod
    def score(self, users: np.ndarray) -> np.ndarray:
        """Dense (len(users), n_items) score matrix; higher is better."""

    def recommend(self, users: np.ndarray, k: int, batch: int = 1024) -> tuple[np.ndarray, np.ndarray]:
        items, scores = [], []
        for s in range(0, len(users), batch):
            u = users[s : s + batch]
            sc = self.score(u).astype(np.float32, copy=True)
            it, v = top_k_unseen(sc, self.seen[u], k)
            items.append(it)
            scores.append(v)
        return np.vstack(items), np.vstack(scores)


def top_k_unseen(scores: np.ndarray, seen: sp.csr_matrix, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k items per row after masking items the user already interacted with."""
    rows, cols = seen.nonzero()
    scores[rows, cols] = -np.inf
    part = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    items = np.take_along_axis(part, order, axis=1)
    return items, np.take_along_axis(part_scores, order, axis=1)
