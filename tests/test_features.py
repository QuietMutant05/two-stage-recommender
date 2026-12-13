import numpy as np

from recsys.candidates import EASE, ItemKNN
from recsys.data import encode, leave_last_out
from recsys.features import HistoryStats, build_candidates


def test_candidates_have_labels_features_and_no_target_leak(toy):
    enc = encode(toy)
    train, val, _ = leave_last_out(enc.df)
    nU, nI = enc.n_users, enc.n_items
    gens = {"itemknn": ItemKNN(neighbours=10).fit(train, nU, nI), "ease": EASE(l2=10).fit(train, nU, nI)}
    stats = HistoryStats(train, nU, nI)
    y = np.full(nU, -1)
    y[val["u"]] = val["i"]
    df = build_candidates(gens, np.arange(nU), {"itemknn": 5, "ease": 5}, stats, gens["itemknn"].dense_sim, targets=y)
    assert df["label"].sum() <= nU
    assert {"ease_score", "itemknn_rank", "rrf", "sim_last1", "item_pop"} <= set(df.columns)
    # The validation interaction itself must not be counted in as-of popularity.
    pos = df[df["label"] == 1]
    counts_in_train = np.bincount(train["i"], minlength=nI)
    assert (np.expm1(pos["item_pop"]).round() <= counts_in_train[pos["item"]]).all()


def test_asof_stats_ignore_future(toy):
    enc = encode(toy)
    stats = HistoryStats(enc.df, enc.n_users, enc.n_items)
    item = np.array([enc.df["i"].iloc[0]])
    first_ts = enc.df.loc[enc.df["i"] == item[0], "ts"].min()
    before = stats.item_stats_asof(item, np.array([first_ts - 1]))
    assert before["item_pop"][0] == 0.0
