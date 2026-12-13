import numpy as np
import pytest

from recsys import metrics


def test_target_ranks_and_metrics():
    ranked = np.array([[5, 3, 1], [2, 4, 6], [7, 8, 9]])
    targets = np.array([3, 2, 0])
    r = metrics.target_ranks(ranked, targets)
    assert r.tolist() == [1, 0, -1]
    assert metrics.hit_rate(r, 1) == pytest.approx(1 / 3)
    assert metrics.hit_rate(r, 3) == pytest.approx(2 / 3)
    assert metrics.ndcg(r, 3) == pytest.approx((1 / np.log2(3) + 1.0) / 3)
    assert metrics.mrr(r, 3) == pytest.approx((0.5 + 1.0) / 3)
