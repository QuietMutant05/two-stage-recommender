import numpy as np

from recsys.data import encode, leave_last_out, recency_weights, to_csr


def test_leave_last_out_is_chronological_and_disjoint(toy):
    enc = encode(toy)
    train, val, test = leave_last_out(enc.df)
    assert len(train) + len(val) + len(test) == len(toy)
    assert val["u"].is_unique and test["u"].is_unique
    last_train = train.groupby("u")["ts"].max()
    assert (val.set_index("u")["ts"] >= last_train.loc[val["u"]].to_numpy()).all()
    assert (test.set_index("u")["ts"].sort_index() >= val.set_index("u")["ts"].sort_index()).all()


def test_to_csr_binary(toy):
    enc = encode(toy)
    m = to_csr(enc.df, enc.n_users, enc.n_items)
    assert m.shape == (enc.n_users, enc.n_items)
    assert set(np.unique(m.data)) == {1.0}


def test_recency_weights_latest_is_one(toy):
    enc = encode(toy)
    df = enc.df.sort_values(["u", "ts"])
    w = recency_weights(df, half_life=2)
    last = df.assign(w=w).groupby("u").tail(1)["w"]
    assert np.allclose(last, 1.0)
