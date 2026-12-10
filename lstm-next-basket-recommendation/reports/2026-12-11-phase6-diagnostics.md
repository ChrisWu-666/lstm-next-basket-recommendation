# Phase 6 — Failure analysis, cold start observability and online benchmarking

## Findings from the frozen Phase 4 evaluation cohort

Analysis script: `analysis/phase6_segments.py`; source: saved 1,200 per-user
test-basket Recall@10 rows from the Phase 4 reproducible package.
The published CSV `outputs/phase6_segment_ci.csv` contains paired 3,000-resample
bootstrap 95% percentile confidence intervals.

| Subgroup | Test users | Window popularity Recall@10 | HGB reranker Recall@10 | Gain | Bootstrap 95% CI (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low repeat (≤25%) | 182 | 5.92% | 6.20% | +0.28 pp | −0.46 to +1.06 |
| Mixed repeat (25–75%) | 510 | 21.45% | 23.14% | +1.69 pp | +0.97 to +2.41 |
| High repeat (≥75%) | 508 | 46.46% | 47.95% | +1.49 pp | +0.49 to +2.57 |
| No known target items | 47 | 0.00% | 0.00% | 0.00 pp | 0.00 to 0.00 |

**Interpretation:** The observed ranking gain is clearer in mixed- and
high-repeat segments. In the low-repeat segment, the interval crosses zero.
For baskets with zero known targets, no classifier that only ranks the
3,000-item candidate catalog can achieve a hit. Improving candidate
coverage, especially for new/long-tail products, is the next meaningful
algorithmic objective.

These are descriptive **test-set** subgroup analyses, not new holdout results,
independent users, online experiments or hyperparameter selection.

## API cold-start transparency

The trained Phase 4 HistGradientBoostingClassifier and saved candidate catalog
are unchanged. `deployment/phase5_engine.py` now adds
`input_diagnostics` to recommendation responses:

- `used_history_basket_count`: how many of the last five baskets were used.
- `used_product_events`: how many item events remained after capping each basket at 20.
- `known_product_event_fraction`: how many of those items exist in the trained catalog.
- `cold_start_fallback`: true if no prior items are in the catalog.

When the history is unrecognized, the candidate pool comes from global
popularity, and the already-trained HGB model re-ranks those candidates.
This is explicitly *not* a personalized recommendation in the usual sense.

## Real Render network latency

The old Phase 5 local-loopback latency values are **not cloud latency**.
A bounded HTTP benchmarking script is available at
`deployment/benchmark_http.py`. It warms up the Render instance, then
collects p50, p95, p99, throughput and error counts in serial and
4-concurrent client probes. GitHub Actions
`cloud-api-benchmark.yml` records the result as an artifact; launch
through workflow_dispatch or inspect the first CI run. The network
measurements are specific to the selected GitHub runner, time and workload,
and do not establish production capacity or an SLA.

## Reproduce subgroup analysis

```bash
python lstm-next-basket-recommendation/analysis/phase6_segments.py \
    --per-user /path/to/phase4/results/per_user.csv \
    --output phase6_segment_ci.csv
```

**What is not claimed:** no new trained model, full catalog retraining,
independent cohort improvement, new-item uplift, or production SLA was
established in this phase.
