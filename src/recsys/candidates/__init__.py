"""Stage-1 candidate generators. Each exposes fit(history) and score(users)."""
from .base import CandidateGenerator, top_k_unseen
from .ease import EASE
from .itemknn import ItemKNN
from .popularity import Popularity

REGISTRY = {"popularity": Popularity, "itemknn": ItemKNN, "ease": EASE}

try:  # optional, needs torch
    from .sasrec import SASRec

    REGISTRY["sasrec"] = SASRec
except ImportError:  # pragma: no cover
    SASRec = None  # type: ignore[assignment,misc]

__all__ = ["CandidateGenerator", "top_k_unseen", "EASE", "ItemKNN", "Popularity", "SASRec", "REGISTRY"]
