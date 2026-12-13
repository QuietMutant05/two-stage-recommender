"""Ranking metrics for next-item prediction with a single held-out target per user.

All metrics use *full ranking* over the item catalogue (minus already-seen items),
not sampled negatives, which are known to give misleading comparisons
(Krichene & Rendle, "On Sampled Metrics for Item Recommendation", KDD 2020).
"""
from __future__ import annotations

import numpy as np


def target_ranks(ranked: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """0-based position of each user's target in its ranked list; -1 if absent.

    ranked: (n_users, k) item ids, best first. targets: (n_users,)
    """
    hits = ranked == targets[:, None]
    found = hits.any(axis=1)
    pos = hits.argmax(axis=1)
    return np.where(found, pos, -1)


def hit_rate(ranks: np.ndarray, k: int) -> float:
    return float(np.mean((ranks >= 0) & (ranks < k)))


def ndcg(ranks: np.ndarray, k: int) -> float:
    ok = (ranks >= 0) & (ranks < k)
    gains = np.zeros(len(ranks), dtype=np.float64)
    gains[ok] = 1.0 / np.log2(ranks[ok] + 2.0)
    return float(gains.mean())


def mrr(ranks: np.ndarray, k: int) -> float:
    ok = (ranks >= 0) & (ranks < k)
    rr = np.zeros(len(ranks), dtype=np.float64)
    rr[ok] = 1.0 / (ranks[ok] + 1.0)
    return float(rr.mean())


def report(ranked: np.ndarray, targets: np.ndarray, ks=(10, 20, 50)) -> dict[str, float]:
    r = target_ranks(ranked, targets)
    out: dict[str, float] = {}
    for k in ks:
        if k <= ranked.shape[1]:
            out[f"HR@{k}"] = hit_rate(r, k)
            out[f"NDCG@{k}"] = ndcg(r, k)
    out["MRR@" + str(ranked.shape[1])] = mrr(r, ranked.shape[1])
    return out
