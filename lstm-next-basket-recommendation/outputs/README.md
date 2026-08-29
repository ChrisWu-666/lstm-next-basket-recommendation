# Outputs

This directory is used for generated preprocessing files, trained model artefacts, mappings, plots, and evaluation results.

Typical files include:

```text
train_basket_samples_small.csv
test_basket_samples_small.csv
lstm_model.pt
product_to_index.pkl
index_to_product.pkl
model_config.json
training_loss.csv
training_loss.png
results.csv
```

Generated outputs are excluded from Git by `.gitignore` because some files may be large and can be reproduced by running the project scripts.
