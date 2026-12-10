# Real-data matched-history pilot — 10 December 2026

This is an **additional experimental result** from the user's original Instacart 2017 archive, not a replacement for the dissertation benchmark in `outputs/results.csv`.

## Protocol

- First 1,200 eligible users (>=5 prior orders); per-user earlier training examples, penultimate validation basket, final held-out basket.
- 18,085 training samples, 1,200 validation baskets and 1,200 test baskets.
- Top 3,000 products by *training target* frequency; 70.96% of test item occurrences are representable.
- Both Flat and Basket-aware LSTMs see **the same five most recent baskets**, each capped at 20 items; Flat concatenates the products (up to 100), Basket-aware mean-pools items in each order before an order-level LSTM.
- Embedding 24, LSTM hidden 48, seed 42, max 4 epochs, batch 96, validation-selected repeat-weight grid {0, 0.5, 1, 2, 4}.
- Primary metric: **FullBasket Recall@10**, accounting for all true test items, including out-of-vocabulary misses.

## Real held-out results

| Method | FullBasket Recall@10 | FullBasket HitRate@10 |
|---|---:|---:|
| Global Popularity | 6.52% | 43.50% |
| User-wise Popularity (entire history) | **29.80%** | **82.08%** |
| Window-matched Popularity | **29.68%** | **81.17%** |
| Flat LSTM | 3.47% | 26.67% |
| Flat LSTM + Repeat | 25.03% | 79.42% |
| Basket-aware LSTM | 2.94% | 23.92% |
| Basket-aware LSTM + Repeat | 24.78% | 79.25% |

## Statistical checks

Paired test-user bootstrap, 3,000 resamples (95% percentile intervals), comparing differences in FullBasket Recall@10:

- Basket LSTM − Flat LSTM: **−0.52 percentage points**, CI [−1.09, +0.03].
- Basket+Repeat − Flat+Repeat: **−0.25 pp**, CI [−0.74, +0.22].
- Flat+Repeat − Window-matched Popularity: **−4.65 pp**, CI [−5.62, −3.68].
- Window-matched Popularity − Full-history Popularity: **−0.12 pp**, CI [−0.82, +0.55].

These preliminary CIs are about a single nonrandom user cohort and one training seed. **No evidence that Basket-aware LSTM outperforms Flat LSTM** or that either neural fusion beats the popularity baseline.

## Reproducibility and limits

The runnable scripts, complete per-user results, training loss logs, protocol, and bootstrap/segment CSVs are kept in the separate reproducibility package delivered in the project conversation. They are **not** incorporated into the original training script yet. Do not claim this GitHub repository's existing `src/run_temporal_experiment.py` reproduced these numbers without the separate pilot script.

This is a constrained offline CPU pilot (not full-catalog/production performance), with one seed and 1,200 first eligible users. Both neural models share matched recent historical purchases, but hybrid repeat signals still use full history. No causal claim, online uplift or production latency is asserted.

**Next priority:** rerank on a strong window-matched historical baseline, investigate recency-weighted popularity and sampled-negative ranking losses, then evaluate on more users/seeds with exactly the same candidate set and temporal split.
