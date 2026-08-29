"""Reusable model loading and inference helpers for the Streamlit app."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import torch
from torch import nn

from train_eval import (
    LSTMBasketRecommender,
    build_repeat_scores_from_histories,
    parse_list,
)


def load_product_names(products_path: Path) -> dict[int, str]:
    """Load product names for display only; names are never model inputs."""
    products_path = Path(products_path)
    if not products_path.exists():
        raise FileNotFoundError(
            f"Products file not found: {products_path}. "
            "Place products.csv in the data folder."
        )

    products = pd.read_csv(
        products_path,
        usecols=["product_id", "product_name"],
    )
    return {
        int(row.product_id): str(row.product_name)
        for row in products.itertuples(index=False)
    }


def load_saved_model(
    output_dir: Path,
) -> tuple[
    LSTMBasketRecommender,
    dict[int, int],
    dict[int, int],
    dict[str, Any],
]:
    """Load the trained LSTM, its fixed vocabulary, and saved configuration."""
    output_dir = Path(output_dir)
    device = torch.device("cpu")
    required_paths = {
        "model": output_dir / "lstm_model.pt",
        "product mapping": output_dir / "product_to_index.pkl",
        "reverse product mapping": output_dir / "index_to_product.pkl",
        "model configuration": output_dir / "model_config.json",
    }
    missing = [f"{label}: {path}" for label, path in required_paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required saved model files are missing:\n" + "\n".join(missing)
        )

    with required_paths["product mapping"].open("rb") as file:
        product_to_index = pickle.load(file)
    with required_paths["reverse product mapping"].open("rb") as file:
        index_to_product = pickle.load(file)
    with required_paths["model configuration"].open("r", encoding="utf-8") as file:
        config = json.load(file)

    required_config = {"embedding_dim", "hidden_dim", "num_products"}
    missing_config = required_config - set(config)
    if missing_config:
        raise ValueError(
            "model_config.json is missing required fields: "
            + ", ".join(sorted(missing_config))
        )

    # Keep the exact indexes created during training; never rebuild the vocabulary.
    product_to_index = {
        int(product_id): int(index)
        for product_id, index in product_to_index.items()
    }
    index_to_product = {
        int(index): int(product_id)
        for index, product_id in index_to_product.items()
    }
    num_products = int(config["num_products"])
    expected_num_products = max(index_to_product, default=0) + 1
    if num_products != expected_num_products:
        raise ValueError(
            "Saved mapping is incompatible with model_config.json: "
            f"num_products={num_products}, expected={expected_num_products}."
        )

    model = LSTMBasketRecommender(
        num_products=num_products,
        embedding_dim=int(config["embedding_dim"]),
        hidden_dim=int(config["hidden_dim"]),
    ).to(device)

    try:
        state_dict = torch.load(
            required_paths["model"],
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        # Compatibility with older PyTorch versions without weights_only.
        state_dict = torch.load(required_paths["model"], map_location=device)

    model.load_state_dict(state_dict)
    model.eval()
    return model, product_to_index, index_to_product, config


def recommend_for_user(
    user_id: int,
    model: nn.Module,
    product_to_index: dict[int, int],
    index_to_product: dict[int, int],
    user_sample: Mapping[str, object] | pd.Series,
    product_names: Mapping[int, str],
    repeat_weight: float,
    top_k: int,
    device: torch.device,
) -> list[dict[str, int | float | str]]:
    """Return repeat-aware Top-K recommendations without using target_basket."""
    sample_user_id = int(user_sample["user_id"])
    if sample_user_id != int(user_id):
        raise ValueError(
            f"The selected sample belongs to user_id={sample_user_id}, not {user_id}."
        )

    input_sequence = parse_list(user_sample["input_sequence"])
    full_history = parse_list(user_sample["full_purchase_history"])

    # Products absent from the training vocabulary safely become padding.
    mapped_sequence = [
        product_to_index.get(product_id, 0) if product_id != 0 else 0
        for product_id in input_sequence
    ]
    sequence_tensor = torch.tensor(
        [mapped_sequence],
        dtype=torch.long,
        device=device,
    )

    model.eval()
    with torch.no_grad():
        lstm_scores = model(sequence_tensor)
        repeat_scores = build_repeat_scores_from_histories(
            [full_history],
            product_to_index,
            num_products=len(index_to_product) + 1,
            device=device,
        )
        final_scores = lstm_scores + float(repeat_weight) * repeat_scores

        # Index 0 is reserved for padding and must never be recommended.
        lstm_scores[:, 0] = float("-inf")
        final_scores[:, 0] = float("-inf")
        k = min(int(top_k), final_scores.shape[1] - 1)
        top_indexes = torch.topk(final_scores, k=k, dim=1).indices[0].tolist()

    recommendations: list[dict[str, int | float | str]] = []
    for rank, product_index in enumerate(top_indexes, start=1):
        product_id = index_to_product.get(int(product_index))
        if product_id is None:
            continue
        recommendations.append(
            {
                "rank": rank,
                "product_id": product_id,
                "product_name": product_names.get(
                    product_id,
                    f"Unknown product ({product_id})",
                ),
                "lstm_score": float(lstm_scores[0, product_index].item()),
                "repeat_score": float(repeat_scores[0, product_index].item()),
                "final_score": float(final_scores[0, product_index].item()),
            }
        )

    return recommendations
