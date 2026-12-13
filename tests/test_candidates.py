import numpy as np
import pytest

from recsys.candidates import EASE, ItemKNN, Popularity, top_k_unseen
from recsys.data import encode, leave_last_out


@pytest.mark.parametrize("gen", [Popularity(), ItemKNN(neighbours=10, half_life=3), EASE(l2=10.0)])
def test_generators_never_recommend_seen_items(toy, gen):
    enc = encode(toy)
    train, _, _ = leave_last_out(enc.df)
    gen.fit(train, enc.n_users, enc.n_items)
    users = np.arange(enc.n_users)
    items, _ = gen.recommend(users, 5)
    seen = gen.seen.toarray()
    assert not seen[users[:, None], items].any()


def test_itemknn_learns_planted_sequence(toy):
    enc = encode(toy)
    train, val, _ = leave_last_out(enc.df)
    gen = ItemKNN(neighbours=10, half_life=1).fit(train, enc.n_users, enc.n_items)
    items, _ = gen.recommend(np.arange(enc.n_users), 3)
    target = val.sort_values("u")["i"].to_numpy()
    hit = (items == target[:, None]).any(axis=1).mean()
    assert hit > 0.5


def test_top_k_unseen_orders_descending():
    import scipy.sparse as sp

    scores = np.array([[0.1, 0.9, 0.5, 0.7]], dtype=np.float32)
    seen = sp.csr_matrix(np.array([[0, 1, 0, 0]]))
    items, vals = top_k_unseen(scores.copy(), seen, 2)
    assert items.tolist() == [[3, 2]]
    assert (np.diff(vals[0]) <= 0).all()
