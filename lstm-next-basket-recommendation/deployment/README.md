# Phase 5: Validated next-basket inference API

This public FastAPI service runs a **real, trained** Phase 4 two-stage ranking model. It is not an LSTM model and does not retrain on each request. A compressed export of the original `HistGradientBoostingClassifier` tree structure, Instacart training vocabulary, candidate global popularity counts and a few anonymous demo histories are bundled in `deployment/assets/`.

## Endpoints

- `GET /health`: ready, trained model metadata, candidate catalog size
- `GET /demo-users`: available anonymous Instacart historical user IDs
- `GET /recommend/{user_id}`: actual Top-10 recommendations for an included demo profile
- `POST /recommend`: `{"baskets":[[196,12427],[196,25133]],"top_k":10}` (oldest basket first)
- `GET /protocol`: experimental setup and the **offline** test score (not an online conversion metric)
- `GET /docs`: interactive OpenAPI / Swagger documentation

The model uses the latest five baskets and the last 20 product events of each basket. At most 50 candidates are retrieved using frequency, recency and global popularity. The exported tree ensemble scores each candidate; Top-10 are returned. Output score is the **raw additive logit**, not a calibrated probability. Unknown product IDs contribute no personalized features and cannot appear in the trained catalog.

## Quality verification

- Trained on the user-provided official Instacart 2017 archive, with the exact original Phase 4 configuration (seed 42; 1,200 historical training examples; 25 boosted iterations, 3,000 trained catalog candidates).
- Reloaded compact trees agree with scikit-learn raw scores within **3e-9** on local sample candidates.
- Calling the compact engine for **all 1,200 held-out test users** reproduces **FullBasket Recall@10 = 0.31072070922661754** exactly. Items outside training vocabulary are misses.
- Local TestClient smoke tests: five passed. A **sequential** 200-request, warmed local TestClient benchmark on the development host gave P50 2.76 ms, P95 3.40 ms and mean 2.81 ms. These are **not** Render HTTP timings, concurrency tests, or production SLA measurements.

## Limitations

First 1,200 eligible training users, a fixed 3,000-item training candidate universe and 50-item retrieval limit. Only a handful of public anonymous demo user histories are bundled; send `POST /recommend` for an arbitrary supplied history. No personal information, checkout data, or live Instacart API access. Offline research quality only—do not imply real revenue lift or complete catalog coverage.

## Local run

From the `lstm-next-basket-recommendation/deployment` directory:

```bash
pip install numpy fastapi uvicorn httpx
uvicorn api:api --host 127.0.0.1 --port 8000
python -m unittest -v test_api.py
```

## Model artifact integrity

The encoded model file is the trusted repository-bundled export; it is decoded as JSON (not untrusted pickle). Never decode uploaded or externally supplied model files at request time.