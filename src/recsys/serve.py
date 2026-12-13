"""FastAPI service: GET /recommend/{user_id}?k=10 returns ranked movie recommendations.

Run after `make train`:  uvicorn recsys.serve:app --app-dir src --port 8000
"""
from __future__ import annotations

import os
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .data import load_titles
from .features import build_candidates

ARTIFACTS = Path(os.environ.get("RECSYS_ARTIFACTS", "artifacts"))
app = FastAPI(title="Two-stage recommender", version="0.1.0")


class Item(BaseModel):
    movie_id: int
    title: str | None
    score: float


class Recommendation(BaseModel):
    user_id: int
    items: list[Item]


@lru_cache(maxsize=1)
def bundle() -> dict:
    with open(ARTIFACTS / "bundle.pkl", "rb") as f:
        b = pickle.load(f)
    b["user_index"] = {int(u): i for i, u in enumerate(b["user_ids"])}
    b["titles"] = load_titles(os.environ.get("RECSYS_DATA", "data"))
    return b


def recommend(b: dict, user_id: int, k: int) -> list[Item]:
    if user_id not in b["user_index"]:
        raise KeyError(user_id)
    u = np.array([b["user_index"][user_id]])
    gens = b["gens"]
    sim = gens["itemknn"].dense_sim if "itemknn" in gens else None
    cands = build_candidates(gens, u, b["k_per_gen"], b["stats"], sim)
    cands["s"] = b["ranker"].predict(cands)
    top = cands.nlargest(k, "s")
    raw = b["item_ids"][top["item"].to_numpy()]
    return [Item(movie_id=int(m), title=b["titles"].get(int(m)), score=float(s)) for m, s in zip(raw, top["s"])]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/recommend/{user_id}", response_model=Recommendation)
def get_recommendations(user_id: int, k: int = 10) -> Recommendation:
    if not 1 <= k <= 100:
        raise HTTPException(422, "k must be between 1 and 100")
    try:
        return Recommendation(user_id=user_id, items=recommend(bundle(), user_id, k))
    except KeyError:
        raise HTTPException(404, f"unknown user {user_id}") from None
