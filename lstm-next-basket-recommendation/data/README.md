# Data

The raw Instacart dataset is not included in this repository.

Place the downloaded dataset archive at:

```text
data/instacart.zip
```

The preprocessing script expects the Instacart files used by this project, including `orders.csv`, `order_products__prior.csv`, and `products.csv`.

Run preprocessing from the repository root with:

```powershell
py src\preprocess.py
```

Raw dataset files are excluded from Git by `.gitignore`.
