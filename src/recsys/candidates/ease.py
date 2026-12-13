from __future__ import annotations

import numpy as np
import pandas as pd

from .base import CandidateGenerator


class EASE(CandidateGenerator):
    """Embarrassingly Shallow Autoencoder (Steck, WWW 2019).

    Closed-form item-item model: B = I - P diagMat(1/diag(P)), P = (X^T X + lambda I)^-1,
    with diag(B) = 0. A strong linear baseline that often matches deep models.
    """

    name = "ease"

    def __init__(self, l2: float = 500.0):
        self.l2 = l2

    def _fit(self, history: pd.DataFrame) -> None:
        x = self.seen.astype(np.float64)
        g = (x.T @ x).toarray()
        g[np.diag_indices_from(g)] += self.l2
        p = np.linalg.inv(g)
        b = -p / np.diag(p)
        np.fill_diagonal(b, 0.0)
        self.b = b.astype(np.float32)

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.asarray(self.seen[users] @ self.b)
