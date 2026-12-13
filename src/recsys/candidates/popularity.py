from __future__ import annotations

import numpy as np
import pandas as pd

from .base import CandidateGenerator


class Popularity(CandidateGenerator):
    """Most-popular baseline, optionally restricted to the most recent window of
    the visible log (recent popularity is a much stronger baseline on MovieLens)."""

    name = "popularity"

    def __init__(self, recent_fraction: float = 1.0):
        self.recent_fraction = recent_fraction

    def _fit(self, history: pd.DataFrame) -> None:
        h = history
        if self.recent_fraction < 1.0:
            cutoff = np.quantile(h["ts"].to_numpy(), 1.0 - self.recent_fraction)
            h = h[h["ts"] >= cutoff]
        self.counts = np.bincount(h["i"].to_numpy(), minlength=self.n_items).astype(np.float32)

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.counts, (len(users), self.n_items)).copy()
