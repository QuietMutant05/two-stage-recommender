import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def toy() -> pd.DataFrame:
    """Small synthetic log with a planted sequential pattern (item i -> item i+1)."""
    rng = np.random.default_rng(0)
    rows = []
    for u in range(60):
        start = rng.integers(0, 20)
        for t, i in enumerate(range(start, start + 8)):
            rows.append((u, i, float(rng.integers(1, 6)), 1_000_000 + u * 100 + t * 10))
    return pd.DataFrame(rows, columns=["user", "item", "rating", "ts"])
