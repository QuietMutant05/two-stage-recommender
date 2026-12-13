from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..data import recency_weights, to_csr
from .base import CandidateGenerator


class ItemKNN(CandidateGenerator):
    """Item-item collaborative filtering with cosine similarity, top-k neighbour
    pruning and (optionally) recency-weighted user profiles so recent items count more."""

    name = "itemknn"

    def __init__(self, neighbours: int = 100, shrink: float = 10.0, half_life: int | None = 20):
        self.neighbours = neighbours
        self.shrink = shrink
        self.half_life = half_life

    def _fit(self, history: pd.DataFrame) -> None:
        x = self.seen.astype(np.float32)
        co = (x.T @ x).toarray()
        norms = np.sqrt(np.diag(co))
        sim = co / (np.outer(norms, norms) + self.shrink + 1e-9)
        np.fill_diagonal(sim, 0.0)
        if self.neighbours and self.neighbours < sim.shape[0]:
            drop = np.argpartition(-sim, self.neighbours, axis=1)[:, self.neighbours :]
            np.put_along_axis(sim, drop, 0.0, axis=1)
        self.sim = sp.csr_matrix(sim.T)  # score = profile @ sim.T keeps neighbourhoods per target item
        self.dense_sim = sim  # used for user-item similarity features
        if self.half_life:
            h = history.sort_values(["u", "ts"], kind="stable")
            w = recency_weights(h, self.half_life)
            self.profile = to_csr(h, self.n_users, self.n_items, weights=w)
        else:
            self.profile = self.seen

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.asarray((self.profile[users] @ self.sim.T).todense())
