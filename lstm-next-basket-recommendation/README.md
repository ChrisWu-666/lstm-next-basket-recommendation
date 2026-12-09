# LSTM Next-Basket Recommendation System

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
