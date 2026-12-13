"""End-to-end experiment: candidate generation -> ranker training -> evaluation.

Protocol (leave-last-out, chronological per user):
  * FIT stage   history = train,        target = validation item  -> ranker training data
  * TEST stage  history = train + val,  target = test item        -> reported metrics
Candidate generators are refit (or refreshed) on the longer history for the TEST stage,
exactly as a production system would retrain on all data seen so far.
"""
from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics
from .candidates import REGISTRY
from .data import encode, leave_last_out, load_movielens
from .features import HistoryStats, build_candidates
from .ranker import Ranker, rank_lists

log = logging.getLogger(__name__)


def build_generators(cfg: dict) -> dict:
    gens = {}
    for name, params in cfg["generators"].items():
        if name not in REGISTRY:
            log.warning("Generator %s unavailable (missing dependency?) - skipping", name)
            continue
        gens[name] = REGISTRY[name](**(params or {}))
    return gens


def _targets(split: pd.DataFrame, n_users: int) -> np.ndarray:
    t = np.full(n_users, -1)
    t[split["u"].to_numpy()] = split["i"].to_numpy()
    return t


def run(cfg: dict, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    enc = encode(load_movielens(cfg["data_dir"]))
    train, val, test = leave_last_out(enc.df)
    nU, nI = enc.n_users, enc.n_items
    users = np.arange(nU)
    y_val, y_test = _targets(val, nU), _targets(test, nU)
    log.info("users=%d items=%d train=%d", nU, nI, len(train))

    k_per_gen = {n: p.get("k", 100) for n, p in cfg["candidates"].items()}
    gens = build_generators(cfg)

    # ---------------- FIT stage ----------------
    for name, g in gens.items():
        t0 = time.time()
        if name == "sasrec":
            rng = np.random.default_rng(cfg["seed"])
            es_users = rng.choice(users, size=cfg.get("sasrec_es_users", 1000), replace=False)

            def valid_fn(model, es_users=es_users):
                items, _ = model.recommend(es_users, 10)
                return metrics.ndcg(metrics.target_ranks(items, y_val[es_users]), 10)

            g.valid_fn = valid_fn
        g.fit(train, nU, nI)
        log.info("fit %s in %.0fs", name, time.time() - t0)
    stats_fit = HistoryStats(train, nU, nI)
    sim = gens["itemknn"].dense_sim if "itemknn" in gens else None
    ta = cfg.get("time_aware_item_stats", True)
    cand_fit = build_candidates(gens, users, k_per_gen, stats_fit, sim, targets=y_val, time_aware=ta)
    log.info("fit candidates: %d rows, recall=%.4f", len(cand_fit), cand_fit.groupby("user")["label"].max().mean())

    ranker = Ranker(cfg.get("ranker"), seed=cfg["seed"]).fit(cand_fit, seed=cfg["seed"])

    # ---------------- TEST stage ----------------
    hist_test = pd.concat([train, val], ignore_index=True)
    for name, g in gens.items():
        g.refresh(hist_test, nU, nI)
    stats_test = HistoryStats(hist_test, nU, nI)
    sim = gens["itemknn"].dense_sim if "itemknn" in gens else None
    cand_test = build_candidates(gens, users, k_per_gen, stats_test, sim, targets=y_test, time_aware=ta)

    K = cfg.get("eval_k", 50)
    results: dict[str, dict] = {}
    for name, g in gens.items():
        items, _ = g.recommend(users, K)
        results[name] = metrics.report(items, y_test)
    results["rrf_fusion"] = metrics.report(rank_lists(cand_test, cand_test["rrf"].to_numpy(), users, K), y_test)
    results["two_stage_lgbm"] = metrics.report(rank_lists(cand_test, ranker.predict(cand_test), users, K), y_test)

    recall_union = float(cand_test.groupby("user")["label"].max().mean())
    per_gen_recall = {}
    for name in gens:
        k = k_per_gen.get(name, 100)
        per_gen_recall[name] = float((cand_test.loc[cand_test["label"] == 1, f"{name}_rank"] < k).sum() / nU)
    summary = {
        "dataset": {"users": nU, "items": nI, "interactions": int(len(enc.df))},
        "protocol": "leave-last-out (chronological), full-catalogue ranking, seen items excluded",
        "test_metrics": results,
        "candidate_recall": {"union": recall_union, **{f"{k}@{k_per_gen.get(k,100)}": v for k, v in per_gen_recall.items()}},
        "avg_candidates_per_user": float(len(cand_test) / nU),
        "ranker_best_iteration": int(ranker.model.best_iteration_ or 0),
        "time_aware_item_stats": ta,
        "runtime_sec": round(time.time() - t_start, 1),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    ranker.importance().to_csv(out / "feature_importance.csv", header=["gain"])
    if cfg.get("save_artifacts", True):
        art = Path(cfg.get("artifact_dir", "artifacts"))
        art.mkdir(parents=True, exist_ok=True)
        ranker.model.booster_.save_model(str(art / "ranker.txt"))
        for g in gens.values():  # the early-stopping callback is a local closure: not needed to serve, not picklable
            if hasattr(g, "valid_fn"):
                g.valid_fn = None
        with open(art / "bundle.pkl", "wb") as f:
            pickle.dump({"gens": gens, "ranker": ranker, "stats": stats_test, "k_per_gen": k_per_gen,
                         "user_ids": enc.user_ids, "item_ids": enc.item_ids}, f)
    log.info("done in %.0fs", time.time() - t_start)
    return summary
