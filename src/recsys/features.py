"""Candidate merging and feature construction for the stage-2 ranker.

Everything is computed from the *visible history only* (the data a production system
would have at request time), so the ranker never sees the target interaction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .candidates.base import CandidateGenerator

RRF_K = 60


DAY = 86400


class HistoryStats:
    """Item- and user-level statistics derived from the visible history."""

    def __init__(self, history: pd.DataFrame, n_users: int, n_items: int, recent_fraction: float = 0.05):
        i, u = history["i"].to_numpy(), history["u"].to_numpy()
        self.item_pop = np.log1p(np.bincount(i, minlength=n_items))
        cutoff = np.quantile(history["ts"].to_numpy(), 1.0 - recent_fraction)
        recent = history["ts"].to_numpy() >= cutoff
        self.item_pop_recent = np.log1p(np.bincount(i[recent], minlength=n_items))
        cnt = np.bincount(i, minlength=n_items)
        self.item_mean_rating = np.where(
            cnt > 0, np.bincount(i, weights=history["rating"].to_numpy(), minlength=n_items) / np.maximum(cnt, 1), np.nan
        )
        first = np.full(n_items, np.nan)
        g = history.groupby("i")["ts"].min()
        first[g.index.to_numpy()] = g.to_numpy()
        self.item_first_ts = first

        ucnt = np.bincount(u, minlength=n_users)
        self.user_len = np.log1p(ucnt)
        self.user_mean_rating = np.bincount(u, weights=history["rating"].to_numpy(), minlength=n_users) / np.maximum(ucnt, 1)
        last_ts = history.groupby("u")["ts"].max()
        first_ts = history.groupby("u")["ts"].min()
        self.user_last_ts = np.zeros(n_users)
        self.user_last_ts[last_ts.index.to_numpy()] = last_ts.to_numpy()
        self.user_span_days = np.zeros(n_users)
        self.user_span_days[last_ts.index.to_numpy()] = (last_ts - first_ts).to_numpy() / 86400.0
        # Sorted (item, ts) index for "as-of" statistics: what was known about an item
        # at the moment of this user's last interaction, ignoring other users' future.
        order = np.lexsort((history["ts"].to_numpy(), i))
        self._i_sorted = i[order]
        self._ts_sorted = history["ts"].to_numpy()[order]
        self._key = self._i_sorted.astype(np.int64) * (1 << 32) + self._ts_sorted
        self._rating_csum = np.concatenate([[0.0], np.cumsum(history["rating"].to_numpy()[order])])
        h = history.sort_values(["u", "ts"], kind="stable")
        self.last_items = {int(k): v.to_numpy()[-5:] for k, v in h.groupby("u")["i"]}


    def item_stats_asof(self, items: np.ndarray, t: np.ndarray, window_days: int = 30) -> dict[str, np.ndarray]:
        """Item popularity / rating / age computed only from interactions at or before t."""
        start = np.searchsorted(self._i_sorted, items, side="left")
        end_t = np.searchsorted(self._key, items.astype(np.int64) * (1 << 32) + t, side="right")
        start_w = np.searchsorted(self._key, items.astype(np.int64) * (1 << 32) + (t - window_days * DAY), side="left")
        cnt = end_t - start
        cnt_w = end_t - np.maximum(start_w, start)
        mean_r = np.where(cnt > 0, (self._rating_csum[end_t] - self._rating_csum[start]) / np.maximum(cnt, 1), np.nan)
        has_any = start < len(self._i_sorted)
        first = np.where(has_any, self._ts_sorted[np.minimum(start, len(self._ts_sorted) - 1)], np.nan)
        age = np.where(cnt > 0, (t - first) / DAY, np.nan)
        return {"item_pop": np.log1p(cnt), f"item_pop_{window_days}d": np.log1p(cnt_w),
                "item_mean_rating": mean_r, "item_age_days": age}


def _full_ranks(scores: np.ndarray) -> np.ndarray:
    """Rank (0 = best) of every item within its row."""
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(scores.shape[1])[None, :].repeat(len(scores), 0), axis=1)
    return ranks


def build_candidates(
    gens: dict[str, CandidateGenerator],
    users: np.ndarray,
    k_per_gen: dict[str, int],
    stats: HistoryStats,
    item_sim: np.ndarray | None,
    targets: np.ndarray | None = None,
    batch: int = 512,
    time_aware: bool = True,
) -> pd.DataFrame:
    """Union of each generator's top-k unseen items, with every generator's score and
    full-catalogue rank as features, plus history features. One row per (user, item)."""
    any_gen = next(iter(gens.values()))
    frames = []
    for s in range(0, len(users), batch):
        u = users[s : s + batch]
        seen = any_gen.seen[u]
        rows, cols = seen.nonzero()
        dense, ranks = {}, {}
        for name, g in gens.items():
            sc = g.score(u).astype(np.float32, copy=True)
            sc[rows, cols] = -np.inf
            dense[name] = sc
            ranks[name] = _full_ranks(sc)
        mask = np.zeros_like(next(iter(dense.values())), dtype=bool)
        for name, r in ranks.items():
            mask |= r < k_per_gen.get(name, 100)
        bu, bi = np.nonzero(mask)
        feat = {"user": u[bu], "item": bi}
        rrf = np.zeros(len(bu))
        for name in gens:
            feat[f"{name}_score"] = dense[name][bu, bi]
            r = ranks[name][bu, bi]
            feat[f"{name}_rank"] = r
            rrf += 1.0 / (RRF_K + r)
        feat["rrf"] = rrf
        frames.append(pd.DataFrame(feat))
    df = pd.concat(frames, ignore_index=True)

    uu, ii = df["user"].to_numpy(), df["item"].to_numpy()
    if time_aware:
        for k, v in stats.item_stats_asof(ii, stats.user_last_ts[uu].astype(np.int64)).items():
            df[k] = v
    else:  # global statistics: leak other users' future interactions (kept for the ablation)
        df["item_pop"] = stats.item_pop[ii]
        df["item_pop_recent"] = stats.item_pop_recent[ii]
        df["item_mean_rating"] = stats.item_mean_rating[ii]
        df["item_age_days"] = (stats.user_last_ts[uu] - stats.item_first_ts[ii]) / 86400.0
    df["user_len"] = stats.user_len[uu]
    df["user_mean_rating"] = stats.user_mean_rating[uu]
    df["user_span_days"] = stats.user_span_days[uu]
    if item_sim is not None:
        lu = np.array([np.pad(stats.last_items.get(int(x), np.array([], int)), (5, 0), constant_values=-1)[-5:]
                       for x in range(len(stats.user_len))])
        last = lu[uu]
        sims = np.where(last >= 0, item_sim[np.maximum(last, 0), ii[:, None]], np.nan)
        df["sim_last1"] = sims[:, -1]
        df["sim_last5_max"] = np.nanmax(np.where(np.isnan(sims), -np.inf, sims), axis=1)
        df["sim_last5_mean"] = np.nanmean(sims, axis=1)
    if targets is not None:
        tmap = np.full(len(stats.user_len), -1)
        tmap[users] = targets
        df["label"] = (tmap[uu] == ii).astype(np.int8)
    return df.sort_values(["user"], kind="stable").reset_index(drop=True)


FEATURE_EXCLUDE = {"user", "item", "label"}


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in FEATURE_EXCLUDE]
