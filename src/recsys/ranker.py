"""Stage-2 learning-to-rank model (LightGBM LambdaMART)."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import feature_columns


class Ranker:
    def __init__(self, params: dict | None = None, seed: int = 42):
        defaults = dict(
            objective="lambdarank", metric="ndcg", eval_at=[10], n_estimators=1000, learning_rate=0.05,
            num_leaves=63, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            lambdarank_truncation_level=20, random_state=seed, verbose=-1, n_jobs=4,
        )
        self.params = {**defaults, **(params or {})}
        self.model: lgb.LGBMRanker | None = None
        self.features: list[str] = []

    @staticmethod
    def _groups(df: pd.DataFrame) -> np.ndarray:
        return df.groupby("user", sort=False).size().to_numpy()

    def fit(self, df: pd.DataFrame, valid_frac: float = 0.1, seed: int = 42) -> "Ranker":
        # Users whose target was not retrieved contribute no positive and no gradient.
        has_pos = df.groupby("user")["label"].transform("max") > 0
        df = df[has_pos]
        users = df["user"].unique()
        rng = np.random.default_rng(seed)
        valid_users = set(rng.choice(users, size=int(len(users) * valid_frac), replace=False))
        is_valid = df["user"].isin(valid_users).to_numpy()
        tr, va = df[~is_valid], df[is_valid]
        self.features = feature_columns(df)
        self.model = lgb.LGBMRanker(**self.params)
        self.model.fit(
            tr[self.features], tr["label"], group=self._groups(tr),
            eval_set=[(va[self.features], va["label"])], eval_group=[self._groups(va)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        return self.model.predict(df[self.features], num_iteration=self.model.best_iteration_)

    def importance(self) -> pd.Series:
        assert self.model is not None
        imp = self.model.booster_.feature_importance(importance_type="gain")
        return pd.Series(imp, index=self.features).sort_values(ascending=False)


def rank_lists(df: pd.DataFrame, score: np.ndarray, users: np.ndarray, k: int) -> np.ndarray:
    """Turn per-candidate scores into a (len(users), k) array of item ids; -1 pads."""
    tmp = pd.DataFrame({"user": df["user"].to_numpy(), "item": df["item"].to_numpy(), "s": score})
    tmp = tmp.sort_values(["user", "s"], ascending=[True, False], kind="stable")
    tmp["pos"] = tmp.groupby("user").cumcount()
    tmp = tmp[tmp["pos"] < k]
    out = np.full((users.max() + 1, k), -1, dtype=np.int64)
    out[tmp["user"].to_numpy(), tmp["pos"].to_numpy()] = tmp["item"].to_numpy()
    return out[users]
