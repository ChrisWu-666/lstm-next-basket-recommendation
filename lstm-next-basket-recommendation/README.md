# LSTM Next-Basket Recommendation System

> **New Phase 4 (10 Dec 2026):** [Two-stage candidate retrieval + learned reranking study](reports/2026-12-10-two-stage-real-data-pilot.md). On the same 1,200-user offline cohort used for the matched-history pilot, a non-neural gradient-boosted reranker achieved **31.07%** FullBasket Recall@10 versus **29.68%** for matched-window popularity (+1.39 pp; paired bootstrap 95% interval +0.86 to +1.93 pp). Two further seeds achieved 30.83% and 30.98%. **The reranker is scikit-learn HGB, not LSTM.** Training scripts and full per-user outputs were delivered separately in a reproducible ZIP; the public Streamlit dashboard displays the committed summary CSVs. The original dissertation benchmark is unchanged.


> **New real-data report (10 Dec 2026):** [Matched-history 1,200-user pilot](reports/2026-12-10-matched-history-pilot.md) compares Flat LSTM, Basket-aware LSTM and matched-window popularity on the user's original Instacart data. It finds the popularity baseline strongest; the separate pilot scripts/results archive is delivered in the project conversation. The older dissertation results below remain unchanged.\n\n
This MSc dissertation project predicts a customer's next Instacart basket from that customer's previous orders. It compares an LSTM-based recommender and an LSTM with a repeat-purchase signal against simple popularity baselines.

Instacart `user_id` is used to construct chronological customer histories and retain traceability in the sample files. It is not passed to the LSTM and there is no user embedding.

## Method

1. Merge `orders.csv` and `order_products__prior.csv` by `order_id`.
2. Use up to 20,000 customers and keep products with frequency of at least 10.
3. Sort each user's orders by `order_number` and each basket by `add_to_cart_order`.
4. Treat every order as a basket containing multiple products.
5. Flatten previous baskets into a product history.
6. Keep the latest 20 input products and left-pad shorter histories with `0`.
7. Predict every product in the next order using a multi-hot target basket.
8. Hold out each user's final next-basket sample for testing.

## Models

- **Global Popularity**: Top-10 products from training target baskets.
- **User-wise Popularity**: Top-10 products from the customer's previous purchase history.
- **LSTM**: Product Embedding -> LSTM -> Linear product scores.
- **LSTM + Repeat Signal**: LSTM scores re-ranked using repeat frequencies from the customer's previous purchase history.

The LSTM uses weighted BCEWithLogitsLoss for multi-label learning. The final model uses an embedding size of 64, hidden size of 128, batch size of 256, learning rate of 0.001, 3 training epochs, a maximum input length of 20, and a repeat weight of 1.0.

Product indexes are built from the training samples only. Test target products that never appear in the training vocabulary are excluded safely during evaluation, and the script reports the unseen test product count and ratio.

## Project Structure

```text
lstm-next-basket-recommendation/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── app.py
│   ├── inference.py
│   ├── preprocess.py
│   └── train_eval.py
├── data/
│   └── README.md
└── outputs/
    └── README.md
```

## Requirements

- Python 3
- pandas
- numpy
- PyTorch
- matplotlib
- Streamlit

Install the dependencies from the repository root:

```powershell
py -m pip install -r requirements.txt
```

## Dataset Setup

The raw Instacart dataset is not included in this repository.

Place the dataset archive at:

```text
data/instacart.zip
```

The project uses the Instacart Online Grocery Shopping Dataset 2017, including `orders.csv`, `order_products__prior.csv`, and `products.csv`.

## Run the Project

### 1. Preprocess the data

```powershell
py src\preprocess.py
```

Preprocessing creates:

```text
outputs/train_basket_samples_small.csv
outputs/test_basket_samples_small.csv
```

Both sample files contain:

```text
user_id,input_sequence,full_purchase_history,target_basket
```

`input_sequence` contains the latest 20 products for the LSTM input. `full_purchase_history` contains all products before the target basket and is used for repeat and User-wise Popularity signals.

### 2. Train and evaluate

```powershell
py src\train_eval.py
```

Training creates files such as:

```text
outputs/lstm_model.pt
outputs/product_to_index.pkl
outputs/index_to_product.pkl
outputs/model_config.json
outputs/training_loss.csv
outputs/training_loss.png
outputs/results.csv
```

`train_eval.py` only needs to be run when retraining the model or regenerating the evaluation results.

The evaluation file contains the following metrics:

```text
Model,Basket_Recall@10,Basket_HitRate@10,Repeat_Recall@10,Repeat_HitRate@10,NewItem_Recall@10,NewItem_HitRate@10
```

Basket Recall@10 measures the proportion of the actual next basket recovered in the Top-10 recommendations. Basket HitRate@10 is 1 when at least one actual basket item appears in the Top-10 and 0 otherwise.

### 3. Start the Streamlit demonstration

```powershell
py -m streamlit run src\app.py
```

Enter a `user_id` that exists in `outputs/test_basket_samples_small.csv`. The application uses that customer's last available test sample and displays the LSTM + Repeat Signal Top-10 recommendations.

Product names are loaded from `data/products.csv` for display only and are not used as model inputs.

Large generated files, including the trained model and product mappings, are not included in this repository. They can be recreated by running the preprocessing and training steps above.

## V2: chronological validation experiment (new, optional)

The repository now includes a **separate, reproducible experiment runner** that
addresses two limitations in the original dissertation prototype:

1. **Chronological validation before testing:** for customers with at least four
   previous orders (three target examples), earlier examples train the model,
   the penultimate target is the validation basket, and the final target is
   reserved for testing. This is a *within-customer temporal evaluation*, not a
   user-disjoint holdout. Customers without enough history are excluded and
   counted in the protocol report.
2. **Train-only candidate vocabulary:** all orders are initially retained
   without future-dependent frequency filtering; the product-to-index mapping
   is fitted exclusively on training samples.

The runner now uses per-epoch validation Recall@10 and NDCG@10 to select the best saved checkpoint (early stopping, patience 3 by default), applies gradient clipping to stabilize the recurrent model, and uses validation Recall@10 to select the repeat weight. Specifically, the original description was: the runner trains the existing flat-product LSTM, uses validation Recall@10 to
choose the repeat weight among `0, .25, .5, 1, 2, 4` (NDCG as a tie-breaker),
and performs a single held-out test evaluation. Each model's chosen epoch and weight are recorded in protocol.json. It also exports Precision@10,
NDCG@10 and catalog coverage alongside the previous basket metrics. The old
`outputs/results.csv` is **not overwritten**.

### Run with your local Instacart data

From the nested `lstm-next-basket-recommendation/` directory, place the
Instacart archive at `data/instacart.zip`, then run:

```bash
pip install -r requirements.txt
# Baseline: flattened recent product history
python src/run_temporal_experiment.py --architecture flat --zip-path data/instacart.zip --max-users 2000 --epochs 8 --patience 3

# Alternative: preserve basket boundaries and mean-pool product embeddings per basket
python src/run_temporal_experiment.py --architecture basket --basket-count 10 --basket-width 30 --zip-path data/instacart.zip --max-users 2000 --epochs 8 --patience 3
```

For a fair comparison, use identical `--max-users`, `--epochs`, `--seed`,
`--embedding-dim` and `--hidden-dim` settings. Both architectures use the
same per-user temporal split and training-only product mapping. The basket
model's input retains up to 10 prior baskets and 30 products per basket,
while the flat model retains the most recent 20 products; these different
information windows are *not* a perfectly matched-input ablation.

Start on a smaller sample to confirm runtime/memory. Set `--max-users 20000`
when you have enough RAM and CPU time. The new runner saves artifacts under
`outputs/temporal_v2/flat/` or `outputs/temporal_v2/basket/`:

- `protocol.json`: model configuration, eligible user counts, and split sizes
- `loss.csv`: train loss per epoch plus validation Recall@10, NDCG@10 and selected weight
- `validation_grid.csv`: ALL candidate repeat weights on validation only
- `test_results.csv`: final holdout evaluation with validation-selected weight

The test report also includes `Unseen_Test_Item_Rate`: the proportion of true
holdout product occurrences missing from the training vocabulary. Current
ranking metrics exclude those unrepresentable items; interpret Recall@10
alongside the unseen rate, not as full-catalog recall.

**No new full-dataset experiment has been run or claimed in this repository.**
The original benchmark used a different cohort and filtering protocol, so
new V2 results are **not** a directly comparable improvement. The basket-aware LSTM now has an executable end-to-end training/evaluation
runner, but it still has **no recorded real-data result** in the repository.

### Why this matters for algorithm interviews

- Product history and next-basket *labels* must use only past data at each
  sample date; a post-hoc user-level holdout is different from a user-disjoint split.
- Hyperparameters must be chosen on validation, not because they look best on test.
- Accuracy alone is inappropriate for multi-item recommendation; compare
  ranking quality and item coverage, and report repeat/new-item performance.
- Demonstrating a strong User-wise Popularity baseline is more meaningful
  than claiming a neural model wins when it does not.

## Portfolio upgrades (December 2026)

- Added a public benchmark dashboard driven only by the saved `outputs/results.csv` and `training_loss.csv` files. It honestly displays all four methods, the six evaluation metrics and limitations without bundling Instacart raw data or trained weights.
- Added `src/experiment_report.py` (metric visualizations and training diagnostics), `src/benchmark_app.py` (lightweight public Streamlit entry point), and improved `src/app.py` (benchmark tab and local per-user inference tab).
- Added `src/basket_aware.py` as an **untrained prototype** that preserves basket boundaries using pooled product embeddings followed by a basket-wise LSTM; no numerical result is claimed for that model.
- Added synthetic unit tests under `tests/` and a GitHub Actions workflow. CI results must be checked separately.
- Added root `Dockerfile` and `render.yaml` for a public *benchmark-only* site with no model weights. The `src/app.py` **live recommendation tab still needs** the local Instacart data and trained artifacts.

### Run the public benchmark locally

From the **nested project directory** `lstm-next-basket-recommendation/`:

```bash
python -m pip install pandas streamlit
streamlit run src/benchmark_app.py
```

### Algorithmic limitations and next experiments

The raw LSTM uses the latest 20 **products**, flattening basket boundaries, while User-wise Popularity counts **full user history**. This is not a fully matched-history comparison. Also, the last sample of each user is tested, while their earlier history samples can appear in training (not a user-disjoint split). The product-frequency filter is computed before the split, which should be refactored to avoid future-information dependence. The loss decreases over three epochs, but this is not evidence of test-set improvement or convergence.

Recommended next experiments: (1) build validation baskets per user before test, (2) tune repeat weights/epochs on validation instead of test, (3) preserve basket order and compare matched history lengths, (4) compare cold-start and repeat/new-item metrics, and (5) only report a proposed method's gains after rerunning the full pipeline on the same data.

## Experimental Results

The final evaluation used 19,992 test baskets.

| Model | Basket Recall@10 | Basket HitRate@10 |
|---|---:|---:|
| Global Popularity | 0.072402 | 0.452981 |
| User-wise Popularity | **0.330398** | **0.848890** |
| LSTM | 0.044059 | 0.274710 |
| LSTM + Repeat Signal | 0.139417 | 0.606092 |

User-wise Popularity achieved the best overall performance. Adding the
repeat purchase signal improved the LSTM results for the overall basket
and repeat-item recommendations, although the results for new-item
recommendations were lower.

## Notes

- Raw Instacart data is not committed to this repository.
- Generated model files and large output artefacts are excluded by `.gitignore`.
- The Streamlit interface is a technical demonstration of the recommendation pipeline.
