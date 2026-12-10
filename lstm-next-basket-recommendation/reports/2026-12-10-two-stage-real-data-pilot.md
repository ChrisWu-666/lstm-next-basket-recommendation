# Instacart Next-Basket Recommendation — Phase 4 Real-Data Experiment

**Status:** completed on the user-supplied Instacart 2017 archive. This is an offline pilot, **not** an online A/B test or a production recommender.

## Objective

Investigate whether a practical **two-stage candidate retrieval + learned reranking** system improves full-basket Recall@10 over strong user-history baselines. Previous pilots showed that both Flat LSTM and Basket-aware LSTM were weaker than simple user-wise frequency ranking.

## Protocol

- User cohort: first **1,200 eligible users** with at least five prior orders (same deterministic cohort and split as Phase 3; non-random and not a user-disjoint split).
- Chronological within-user split: **18,085 training examples**, **1,200 validation baskets**, **1,200 final test baskets**.
- Candidate catalog: **3,000** product IDs ranked by *training targets only*. **70.96%** of the true held-out product occurrences are in this training vocabulary. Items outside it are counted as misses.
- Historical features: **last 5 baskets**, last **20 items per basket**, consistently for the matched-window baseline, recency baseline and two-stage recommender.
- Stage 1 (retrieval): **50 candidates**, mixing user frequency, decayed purchase recency, and global popularity. Candidate retrieval's maximum achievable FullBasket Recall@50 (before reranking) is **44.01%**.
- Stage 2 (reranking): `HistGradientBoostingClassifier` with **15 non-target features** (frequency, weighted recency, gap, basket occurrence count, global popularity, history size, etc.) trained using **1,200 randomly selected chronological training examples**, seed=42, `max_iter=25` and a fixed set of hyperparameters.
- Model/recency interpolation coefficient was selected **only on the validation set** among `{0, .25, .5, .75, 1}`; best weight was **1.0**, so the final selected method is **pure trained reranking** of the retrieved candidates, not a blended score.
- Test result calculation uses all 1,200 final baskets and counts out-of-vocabulary purchases as missed targets. No final test tuning.
- The underlying trained model is not published as a production binary; all results were generated offline using the included code and input ZIP.

## Primary held-out results (seed 42)

| Method | FullBasket Recall@10 | HitRate@10 | FullBasket NDCG@10 |
|---|---:|---:|---:|
| Window-matched Popularity | 29.68% | 81.17% | 37.23% |
| Full-history Popularity | 29.80% | 82.08% | 37.32% |
| Recency-weighted Popularity | 30.47% | 81.50% | 38.38% |
| **Two-stage HGB Reranker** | **31.07%** | **82.50%** | **39.11%** |

**The two-stage reranker beats the window-matched popularity baseline by +1.39 percentage points absolute FullBasket Recall@10 (+4.68% relative)** in this particular held-out cohort.

## Paired bootstrap on held-out users

5,000 paired resamples of the 1,200 test users, seed=20261210, percentile 95% intervals. The same held-out users are evaluated by all four methods.

| Comparison | Recall@10 difference | 95% bootstrap interval |
|---|---:|---:|
| HGB Reranker – Window-matched Popularity | **+1.39 pp** | **[+0.86, +1.93] pp** |
| HGB Reranker – Full-history Popularity | +1.27 pp | [+0.53, +2.03] pp |
| HGB Reranker – Recency-weighted Popularity | +0.61 pp | [+0.23, +1.01] pp |
| Recency-weighted – Window-matched Popularity | +0.78 pp | [+0.16, +1.41] pp |

These are **within-cohort uncertainty intervals** from fixed predictions, not an estimate of across-cohort, across-hyperparameter or live-business variance.

## Multi-seed check of learned reranker

| Random training seed | Reranker FullBasket Recall@10 | Selected validation alpha |
|---|---:|---:|
| 42 | **31.07%** | 1.0 |
| 123 | 30.83% | 1.0 |
| 2026 | 30.98% | 1.0 |

These three reranker experiments all beat the identical 29.68% matched-window baseline, but all use the same 1,200 customers and catalog. The result remains a small offline study.

## Segment analysis (seed 42)

| Segment | Test users | Matched-window Recall@10 | HGB Recall@10 |
|---|---:|---:|---:|
| Low repeat fraction (≤25%) | 182 | 5.92% | 6.20% |
| Mid repeat fraction (25%–75%) | 510 | 21.45% | 23.14% |
| High repeat fraction (≥75%) | 508 | 46.46% | 47.95% |
| Small target baskets (≤5) | 370 | 40.15% | 41.23% |
| Large target baskets (>5) | 830 | 25.02% | 26.54% |

A major remaining constraint is **candidate recall ceiling = 44.01% at 50 candidates**; only about 70.96% of test items belong to the train vocabulary. Fresh/new-item retrieval remains a hard problem.

## How to reproduce

From the directory containing this report, with Python 3.11+ and the user-supplied archive at `/path/to/instacart.zip`:

```bash
pip install -r requirements.txt
python two_stage_recommender.py --zip /path/to/instacart.zip --out results --max-users 1200 --top-items 3000 --train-examples 1200 --candidate-budget 50 --max-iter 25 --seed 42
python analyze_phase4.py
python -m unittest -v test_two_stage.py
```

To reproduce seeds 123 and 2026, use the same options with `--seed 123` or `--seed 2026` and separate output directories.

**Important:** `analyze_phase4.py` currently looks for `results/per_user.csv` relative to itself; this matches seed 42 by default. `pilot_v3_reference.py` is included to reuse the Phase 3 Instacart CSV loader and evaluation functions; it is **not** run to retrain both LSTMs in this package.

## Limitations and next steps

- Single non-random user cohort; test cohort overlaps users from training, though test *orders* are future to training and validation orders. Do not generalize to new users or larger catalogs without validation.
- Candidate library restricted to 3,000 items and 50 retrieval candidates per query. Results are not full-catalog recall.
- The reranker uses labels from a subset of prior training examples; broader feature work, catalog/category features and larger training budgets remain unexplored.
- This uses gradient-boosted decision trees **rather than a trained neural LSTM reranker**; it is a legitimate separate recommendation algorithm and can be presented alongside the prior LSTM architectural study. No claim is made that LSTM features contributed to this improvement.
- AUC, business uplift, online CTR/conversion, production throughput and latency were **not** measured.
- Future: negative sampling strategies, co-purchase retrieval, gradient boosted ranker tuning using validation (not test), multi-cohort temporal backtesting, inference latency and checkpoint serialization.

## Source files and result files

- `two_stage_recommender.py`: real-data candidate generation, feature extraction, training, validation selection and final evaluation
- `pilot_v3_reference.py`: shared data loading and benchmark metric methods
- `test_two_stage.py`: five synthetic unit tests
- `analyze_phase4.py`: paired bootstrap and segment analysis
- `results/`: test metrics, validation grid, per-user predictions, CIs, segments and run protocol
- `seed_123/`, `seed_2026/`: additional trained-seed result files

The original Instacart ZIP is intentionally excluded from this package. Its original source and licensing requirements remain with the dataset publisher.