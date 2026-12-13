# Two-Stage Recommender System: Candidate Generation + Learning-to-Rank

The architecture most large recommenders use: several cheap models each propose candidates, then a gradient-boosted ranker with rich features orders them. Built on MovieLens-1M, with a strict time-ordered evaluation and an API on top.

**Result:** the full two-stage system reaches **HR@10 0.262 / NDCG@10 0.149**, ranked against the full catalogue of 3,706 movies. That is **11% better NDCG** than the best single model (the SASRec transformer, 0.243 / 0.134), 2.4x EASE and 7x popularity.

## Why this project

"Recommend the next item" is one of the most common ML problems in e-commerce, streaming and food delivery. This repo shows the pieces an interviewer will ask about: candidate generation vs ranking, a transformer sequence model, leakage-safe features, honest offline evaluation, and serving.

## Data

[MovieLens-1M](https://grouplens.org/datasets/movielens/1m/): 6,040 users, 3,706 movies, 1,000,209 ratings with timestamps. `make train` downloads it automatically (a public mirror on GitHub releases) into `data/`, which is not committed.

## Architecture

```
                 ┌─ Popularity (recent window) ─────── top 50 ─┐
user history ──► ├─ ItemKNN (cosine, recency-weighted) ─ top 100 ┤
                 ├─ EASE (closed-form linear autoencoder) top 100 ┼─► union ≈ 182 candidates per user
                 └─ SASRec (self-attention transformer) ─ top 100 ┘        (SASRec only in the full config)
                                                                              │
     features per (user, candidate): each generator's score and rank, reciprocal-rank fusion,
     similarity to the last 1 and last 5 movies watched, user activity stats,
     item popularity / recent popularity / mean rating / age, all computed "as of" the user's cutoff time
                                                                              │
                                              LightGBM LambdaMART (lambdarank) ──► final top-K
```

Stage 1 is tuned for **recall** (get the right movie into the shortlist). Stage 2 is tuned for **precision at the top** (put it first).

## Evaluation protocol

- **Leave-last-out, chronological.** For every user, the last movie they rated is the test target, the second-last is the validation target, and everything before is history. The model never sees the future.
- **Two stages of fitting, no leakage.** Generators and ranker are trained with history = train and target = validation. For the test, generators are refit on train + validation and the same ranker scores the test target.
- **Full-catalogue ranking.** Every unseen movie is ranked. No "1 positive vs 100 sampled negatives" shortcut, which is known to inflate numbers.
- **Time-aware item features.** Item popularity and mean rating are computed only from ratings before each user's cutoff. A version with global (leaky) stats scored almost the same (HR@10 0.1995 vs 0.1987), which shows the gain is real and not leakage.

## Results (test set, 6,040 users)

Fast config (no neural model, runs in about 25 seconds on a laptop CPU):

| Model | HR@10 | NDCG@10 | HR@50 |
|---|---|---|---|
| Popularity | 0.039 | 0.018 | 0.129 |
| ItemKNN | 0.088 | 0.045 | 0.254 |
| EASE | 0.110 | 0.055 | 0.319 |
| Reciprocal rank fusion of the three | 0.102 | 0.047 | 0.302 |
| **Two-stage LightGBM ranker** | **0.199** | **0.109** | **0.416** |

Candidate recall (share of users whose test movie is in the shortlist): union 0.563; EASE@100 0.453; ItemKNN@100 0.382; Popularity@50 0.129. The ranker can only find what stage 1 finds, so recall is the ceiling.

Most important ranker features: similarity to the last movie watched, EASE score, mean similarity to the last 5 movies, item mean rating. Sequence signals matter most, which is why SASRec is added in the full config.

Full config (adds the SASRec transformer; about 50 minutes on a CPU, most of it SASRec training):

| Model | HR@10 | NDCG@10 | HR@50 |
|---|---|---|---|
| Popularity | 0.039 | 0.018 | 0.129 |
| ItemKNN | 0.088 | 0.045 | 0.254 |
| EASE | 0.110 | 0.055 | 0.319 |
| SASRec (transformer) | 0.243 | 0.134 | 0.482 |
| Reciprocal rank fusion of all four | 0.161 | 0.084 | 0.407 |
| **Two-stage LightGBM ranker** | **0.262** | **0.149** | **0.513** |

With SASRec in stage 1, candidate recall rises from 0.563 to 0.717 (SASRec@100 alone: 0.600), and the ranker's top features become SASRec rank and score, EASE score, item mean rating and similarity to recent movies. Naive fusion of the four lists is worse than SASRec alone (0.161 vs 0.243): weak generators drag a strong one down unless a learned ranker weighs them, which is the point of stage 2.

## How to run

```bash
make install        # Python 3.10+, CPU is enough
make test           # 11 unit tests
make fast           # fast config, ~25 s
make train          # full config with SASRec (transformer), about 50 min on CPU
make serve          # API on http://localhost:8000 (after make train)
curl "http://localhost:8000/recommend/42?k=10"
```

## Repository map

| Path | What it gives you |
|---|---|
| `src/recsys/data.py` | Download, ID encoding, leave-last-out split, sparse matrices |
| `src/recsys/candidates/popularity.py` | Recent-popularity baseline |
| `src/recsys/candidates/itemknn.py` | Item-item collaborative filtering with recency weighting |
| `src/recsys/candidates/ease.py` | EASE linear autoencoder (closed-form solution) |
| `src/recsys/candidates/sasrec.py` | SASRec transformer in PyTorch, trained with full-softmax cross-entropy |
| `src/recsys/features.py` | Candidate union and all ranker features, computed leakage-safe |
| `src/recsys/ranker.py` | LightGBM LambdaMART ranker with early stopping |
| `src/recsys/metrics.py` | HR, NDCG, MRR on full-catalogue ranks |
| `src/recsys/pipeline.py` | End-to-end training and evaluation |
| `src/recsys/serve.py` | FastAPI service |
| `configs/fast.yaml`, `configs/default.yaml` | Fast and full settings |
| `results/fast/`, `results/full/` | Metrics and feature importance from each run |
| `tests/` | Unit tests, run by GitHub Actions on every push |

## Limitations and next steps

- MovieLens ratings are explicit ratings, not clicks or purchases; real e-commerce data is noisier and much larger.
- Stage-1 recall (0.72 with SASRec) caps the final quality. Next: more candidates from a two-tower retrieval model with approximate nearest-neighbour search (FAISS).
- Business-aware re-ranking (diversity, freshness, margin) after the ranker.
- Online A/B test design: offline HR@10 is a proxy for click-through, not the same thing.

## License

MIT
