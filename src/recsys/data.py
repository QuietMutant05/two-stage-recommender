"""Data loading and leakage-safe temporal splitting for MovieLens-1M."""
from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

log = logging.getLogger(__name__)

# MovieLens-1M (GroupLens) as converted to HDF5 by the Spotlight project; same
# 1,000,209 ratings with user_id / item_id / rating / timestamp columns.
ML1M_URL = "https://github.com/maciejkula/recommender_datasets/releases/download/v0.2.0/movielens_1M.hdf5"
# Movie titles (index == MovieLens movie id), from the `implicit` project's copy.
ML1M_TITLES_URL = "https://github.com/benfred/recommender_data/releases/download/v1.0/movielens_1m.hdf5"


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        log.info("Downloading %s -> %s", url, dest)
        urllib.request.urlretrieve(url, dest)  # noqa: S310 (fixed, trusted URL)
    return dest


def load_movielens(data_dir: str | Path) -> pd.DataFrame:
    """Return a DataFrame with columns user, item, rating, ts (raw MovieLens ids)."""
    import h5py

    path = download(ML1M_URL, Path(data_dir) / "movielens_1M.hdf5")
    with h5py.File(path, "r") as f:
        df = pd.DataFrame(
            {
                "user": f["user_id"][:].astype(np.int64),
                "item": f["item_id"][:].astype(np.int64),
                "rating": f["rating"][:].astype(np.float32),
                "ts": f["timestamp"][:].astype(np.int64),
            }
        )
    return df


def load_titles(data_dir: str | Path) -> dict[int, str]:
    """Map raw MovieLens movie id -> title. Optional; only used for display."""
    import h5py

    try:
        path = download(ML1M_TITLES_URL, Path(data_dir) / "movielens_1m_titles.hdf5")
        with h5py.File(path, "r") as f:
            names = f["movie"][:]
        return {i: n.decode("utf-8", "replace") for i, n in enumerate(names) if n}
    except Exception as exc:  # pragma: no cover - display only
        log.warning("Could not load titles: %s", exc)
        return {}


@dataclass
class Encoded:
    """Interactions with contiguous integer ids plus the id maps."""

    df: pd.DataFrame
    n_users: int
    n_items: int
    user_ids: np.ndarray  # index -> raw id
    item_ids: np.ndarray


def encode(df: pd.DataFrame) -> Encoded:
    users, u_idx = np.unique(df["user"].to_numpy(), return_inverse=True)
    items, i_idx = np.unique(df["item"].to_numpy(), return_inverse=True)
    out = df.assign(u=u_idx, i=i_idx)
    return Encoded(out, len(users), len(items), users, items)


def leave_last_out(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-user chronological split.

    For every user, the most recent interaction is the test target, the second most
    recent is the validation target, and everything earlier is training history.
    Ties on timestamp are broken by original row order so the split is deterministic.
    """
    df = df.reset_index(drop=True)
    df = df.assign(_row=np.arange(len(df))).sort_values(["u", "ts", "_row"], kind="stable")
    pos_from_end = df.groupby("u").cumcount(ascending=False)
    test = df[pos_from_end == 0]
    val = df[pos_from_end == 1]
    train = df[pos_from_end >= 2]
    return (x.drop(columns="_row").reset_index(drop=True) for x in (train, val, test))  # type: ignore[return-value]


def to_csr(df: pd.DataFrame, n_users: int, n_items: int, weights: np.ndarray | None = None) -> sp.csr_matrix:
    """Binary (or weighted) user x item matrix from interactions."""
    w = np.ones(len(df), dtype=np.float32) if weights is None else weights.astype(np.float32)
    m = sp.csr_matrix((w, (df["u"].to_numpy(), df["i"].to_numpy())), shape=(n_users, n_items))
    m.sum_duplicates()
    if weights is None:
        m.data[:] = 1.0
    return m


def recency_weights(df: pd.DataFrame, half_life: int) -> np.ndarray:
    """Weight each interaction by 0.5 ** (k / half_life) where k = position from the
    user's most recent interaction (0 = latest). Requires df sorted by user, time."""
    k = df.groupby("u").cumcount(ascending=False).to_numpy()
    return np.power(0.5, k / float(half_life))
