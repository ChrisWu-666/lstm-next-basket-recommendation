"""Train and evaluate a simple LSTM next-basket recommender."""

from __future__ import annotations

import argparse
import ast
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
except ModuleNotFoundError as error:
    if error.name == "torch":
        raise SystemExit(
            "PyTorch is not installed. Please run: py -m pip install -r requirements.txt"
        ) from error
    raise

from preprocess import MAX_INPUT_LENGTH, preprocess


EMBEDDING_DIM = 64
HIDDEN_DIM = 128
BATCH_SIZE = 256
EPOCHS = 3
TOP_K = 10
LEARNING_RATE = 0.001


def parse_list(value: object) -> list[int]:
    """Parse a product list loaded from a CSV cell."""
    if isinstance(value, list):
        return [int(item) for item in value]
    return [int(item) for item in ast.literal_eval(str(value))]


def build_product_mapping(train: pd.DataFrame) -> dict[int, int]:
    """Build product indexes from training data only; index 0 is padding."""
    product_ids: set[int] = set()

    for row in train.itertuples(index=False):
        product_ids.update(item for item in parse_list(row.input_sequence) if item != 0)
        product_ids.update(parse_list(row.full_purchase_history))
        product_ids.update(parse_list(row.target_basket))

    return {
        product_id: index
        for index, product_id in enumerate(sorted(product_ids), start=1)
    }


def analyze_unseen_test_products(
    test: pd.DataFrame,
    product_to_index: dict[int, int],
) -> dict[str, float]:
    """Count test target products that are not in the training vocabulary."""
    total_occurrences = 0
    unseen_occurrences = 0
    unique_test_products: set[int] = set()
    unique_unseen_products: set[int] = set()

    for basket_cell in test["target_basket"]:
        for product_id in parse_list(basket_cell):
            total_occurrences += 1
            unique_test_products.add(product_id)
            if product_id not in product_to_index:
                unseen_occurrences += 1
                unique_unseen_products.add(product_id)

    occurrence_ratio = unseen_occurrences / total_occurrences if total_occurrences else 0.0
    unique_ratio = (
        len(unique_unseen_products) / len(unique_test_products)
        if unique_test_products
        else 0.0
    )

    print("Unseen test products")
    print(
        "  Target product occurrences not in training vocabulary: "
        f"{unseen_occurrences:,}/{total_occurrences:,} ({occurrence_ratio:.4%})"
    )
    print(
        "  Unique target products not in training vocabulary: "
        f"{len(unique_unseen_products):,}/{len(unique_test_products):,} ({unique_ratio:.4%})"
    )

    return {
        "unseen_occurrences": float(unseen_occurrences),
        "total_occurrences": float(total_occurrences),
        "occurrence_ratio": float(occurrence_ratio),
        "unique_unseen": float(len(unique_unseen_products)),
        "unique_total": float(len(unique_test_products)),
        "unique_ratio": float(unique_ratio),
    }


class BasketDataset(Dataset):
    """Product histories and multi-label next-basket targets."""

    def __init__(self, samples: pd.DataFrame, product_to_index: dict[int, int]):
        self.inputs: list[list[int]] = []
        self.target_indexes: list[list[int]] = []
        self.num_outputs = len(product_to_index) + 1

        for row in samples.itertuples(index=False):
            # user_id identifies the history owner but is not a model input.
            sequence = parse_list(row.input_sequence)
            self.inputs.append(
                [product_to_index.get(item, 0) if item != 0 else 0 for item in sequence]
            )

            # Test baskets may contain products unseen during training. Those
            # products are excluded from evaluation/training targets safely.
            known_targets = {
                product_to_index[item]
                for item in parse_list(row.target_basket)
                if item in product_to_index
            }
            self.target_indexes.append(sorted(known_targets))

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sequence = torch.tensor(self.inputs[index], dtype=torch.long)
        target = torch.zeros(self.num_outputs, dtype=torch.float32)
        target[self.target_indexes[index]] = 1.0
        return sequence, target


class LSTMBasketRecommender(nn.Module):
    """Product Embedding -> LSTM -> product score output layer."""

    def __init__(
        self,
        num_products: int,
        embedding_dim: int = EMBEDDING_DIM,
        hidden_dim: int = HIDDEN_DIM,
    ):
        super().__init__()
        self.embedding = nn.Embedding(num_products, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, num_products)

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(sequences)
        _, (hidden, _) = self.lstm(embedded)
        return self.output(hidden[-1])


def train_lstm(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    positive_weights: torch.Tensor,
    epochs: int = EPOCHS,
    learning_rate: float = LEARNING_RATE,
) -> list[float]:
    """Train with multi-hot baskets and return average loss for each epoch."""
    print("Training LSTM")
    # Basket targets are sparse, so positive weights stop negatives from
    # overwhelming the learning signal. Clipping keeps training stable.
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    epoch_losses: list[float] = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        print(f"Training epoch {epoch + 1}/{epochs}")

        for sequences, target_baskets in train_loader:
            sequences = sequences.to(device)
            target_baskets = target_baskets.to(device)

            optimizer.zero_grad()
            scores = model(sequences)
            loss = criterion(scores, target_baskets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        average_loss = total_loss / max(len(train_loader), 1)
        epoch_losses.append(float(average_loss))
        print(f"Epoch {epoch + 1}/{epochs} loss: {average_loss:.4f}")

    return epoch_losses


def calculate_positive_weights(
    train: pd.DataFrame,
    product_to_index: dict[int, int],
    maximum_weight: float = 100.0,
) -> torch.Tensor:
    """Calculate capped per-product weights for sparse multi-label baskets."""
    num_outputs = len(product_to_index) + 1
    positive_counts = torch.zeros(num_outputs, dtype=torch.float32)

    for basket in train["target_basket"]:
        for product_id in set(parse_list(basket)):
            if product_id in product_to_index:
                positive_counts[product_to_index[product_id]] += 1

    negative_counts = len(train) - positive_counts
    weights = negative_counts / positive_counts.clamp(min=1.0)
    weights = weights.clamp(min=1.0, max=maximum_weight)
    weights[0] = 1.0
    return weights


def global_popularity_recommendations(
    train: pd.DataFrame,
    number_of_test_samples: int,
    product_to_index: dict[int, int],
    top_k: int = TOP_K,
) -> list[list[int]]:
    """Give every user the global Top-K products from training target baskets."""
    counts: Counter[int] = Counter()
    for basket in train["target_basket"]:
        counts.update(
            product_id
            for product_id in parse_list(basket)
            if product_id in product_to_index
        )

    popular_products = [
        product_to_index[product_id]
        for product_id, _ in counts.most_common(top_k)
    ]
    return [popular_products for _ in range(number_of_test_samples)]


def user_wise_popularity_recommendations(
    test: pd.DataFrame,
    global_top_products: list[int],
    product_to_index: dict[int, int],
    top_k: int = TOP_K,
) -> list[list[int]]:
    """Recommend frequent products from each user's full previous history."""
    recommendations: list[list[int]] = []

    for history_cell in test["full_purchase_history"]:
        # full_purchase_history contains only products before the target basket.
        personal_counts = Counter(
            product_id
            for product_id in parse_list(history_cell)
            if product_id != 0 and product_id in product_to_index
        )
        selected = [
            product_to_index[product_id]
            for product_id, _ in personal_counts.most_common(top_k)
        ]

        # Fill short personal lists with non-duplicate global popular products.
        for global_item in global_top_products:
            if len(selected) >= top_k:
                break
            if global_item not in selected:
                selected.append(global_item)

        recommendations.append(selected[:top_k])

    return recommendations


def build_repeat_scores_from_histories(
    histories: list[list[int]],
    product_to_index: dict[int, int],
    num_products: int,
    device: torch.device,
) -> torch.Tensor:
    """Create normalized repeat-frequency scores from full purchase histories."""
    repeat_scores = torch.zeros((len(histories), num_products), dtype=torch.float32)

    for row_index, history in enumerate(histories):
        mapped_history = [
            product_to_index[product_id]
            for product_id in history
            if product_id != 0 and product_id in product_to_index
        ]
        if not mapped_history:
            continue

        personal_counts = Counter(mapped_history)
        max_count = max(personal_counts.values())
        for product_index, count in personal_counts.items():
            repeat_scores[row_index, product_index] = count / max_count

    return repeat_scores.to(device)


def lstm_and_repeat_recommendations(
    model: nn.Module,
    test_loader: DataLoader,
    test_histories: list[list[int]],
    product_to_index: dict[int, int],
    device: torch.device,
    repeat_weight: float = 1.0,
    top_k: int = TOP_K,
) -> tuple[list[list[int]], list[list[int]]]:
    """Generate raw LSTM and repeat-signal re-ranked recommendations."""
    recommendations: list[list[int]] = []
    repeat_recommendations: list[list[int]] = []
    num_products = len(product_to_index) + 1
    history_offset = 0
    model.eval()

    with torch.no_grad():
        for sequences, _ in test_loader:
            batch_size = len(sequences)
            sequences = sequences.to(device)
            lstm_scores = model(sequences)

            # Repeat signal uses the full previous history, never target_basket.
            batch_histories = test_histories[history_offset : history_offset + batch_size]
            history_offset += batch_size
            repeat_scores = build_repeat_scores_from_histories(
                batch_histories,
                product_to_index,
                num_products,
                device,
            )
            combined_scores = lstm_scores + repeat_weight * repeat_scores

            # Padding is never a valid recommendation for either method.
            lstm_scores[:, 0] = float("-inf")
            combined_scores[:, 0] = float("-inf")
            k = min(top_k, lstm_scores.shape[1] - 1)
            recommendations.extend(torch.topk(lstm_scores, k=k, dim=1).indices.cpu().tolist())
            repeat_recommendations.extend(
                torch.topk(combined_scores, k=k, dim=1).indices.cpu().tolist()
            )

    return recommendations, repeat_recommendations


def build_evaluation_targets(
    test: pd.DataFrame,
    product_to_index: dict[int, int],
) -> tuple[list[set[int]], list[set[int]], list[set[int]]]:
    """Build known actual, repeated, and new target sets for every test sample."""
    actual_baskets: list[set[int]] = []
    repeated_baskets: list[set[int]] = []
    new_item_baskets: list[set[int]] = []

    for row in test.itertuples(index=False):
        history_product_ids = {
            item
            for item in parse_list(row.full_purchase_history)
            if item != 0 and item in product_to_index
        }
        target_product_ids = {
            item for item in parse_list(row.target_basket) if item in product_to_index
        }
        repeated_product_ids = target_product_ids & history_product_ids
        new_product_ids = target_product_ids - history_product_ids

        actual_baskets.append({product_to_index[item] for item in target_product_ids})
        repeated_baskets.append({product_to_index[item] for item in repeated_product_ids})
        new_item_baskets.append({product_to_index[item] for item in new_product_ids})

    return actual_baskets, repeated_baskets, new_item_baskets


def evaluate_baskets(
    recommendations: list[list[int]],
    actual_baskets: list[set[int]],
    repeated_baskets: list[set[int]],
    new_item_baskets: list[set[int]],
) -> dict[str, float]:
    """Calculate overall, repeated-item, and new-item basket metrics."""
    if not actual_baskets:
        return {
            "Basket_Recall@10": 0.0,
            "Basket_HitRate@10": 0.0,
            "Repeat_Recall@10": 0.0,
            "Repeat_HitRate@10": 0.0,
            "NewItem_Recall@10": 0.0,
            "NewItem_HitRate@10": 0.0,
        }

    basket_recalls: list[float] = []
    basket_hits: list[float] = []
    repeat_recalls: list[float] = []
    repeat_hits: list[float] = []
    new_item_recalls: list[float] = []
    new_item_hits: list[float] = []

    for recommended, actual, repeated, new_items in zip(
        recommendations,
        actual_baskets,
        repeated_baskets,
        new_item_baskets,
    ):
        recommended_set = set(recommended)

        basket_overlap = len(recommended_set & actual)
        basket_recalls.append(basket_overlap / len(actual) if actual else 0.0)
        basket_hits.append(1.0 if basket_overlap > 0 else 0.0)

        # Skip samples without repeated items for both repeated-item metrics.
        if repeated:
            repeat_overlap = len(recommended_set & repeated)
            repeat_recalls.append(repeat_overlap / len(repeated))
            repeat_hits.append(1.0 if repeat_overlap > 0 else 0.0)

        # Skip samples without new items for both new-item metrics.
        if new_items:
            new_overlap = len(recommended_set & new_items)
            new_item_recalls.append(new_overlap / len(new_items))
            new_item_hits.append(1.0 if new_overlap > 0 else 0.0)

    return {
        "Basket_Recall@10": float(np.mean(basket_recalls)),
        "Basket_HitRate@10": float(np.mean(basket_hits)),
        "Repeat_Recall@10": float(np.mean(repeat_recalls)) if repeat_recalls else 0.0,
        "Repeat_HitRate@10": float(np.mean(repeat_hits)) if repeat_hits else 0.0,
        "NewItem_Recall@10": (
            float(np.mean(new_item_recalls)) if new_item_recalls else 0.0
        ),
        "NewItem_HitRate@10": (
            float(np.mean(new_item_hits)) if new_item_hits else 0.0
        ),
    }


def print_test_summary(
    actual_baskets: list[set[int]],
    repeated_baskets: list[set[int]],
    new_item_baskets: list[set[int]],
) -> None:
    """Print dataset counts and average basket composition."""
    print("Test basket summary")
    print(f"  Number of test baskets: {len(actual_baskets):,}")
    print(
        "  Baskets with repeated items: "
        f"{sum(bool(items) for items in repeated_baskets):,}"
    )
    print(
        "  Baskets with new items: "
        f"{sum(bool(items) for items in new_item_baskets):,}"
    )
    print(
        "  Average target basket size: "
        f"{np.mean([len(items) for items in actual_baskets]):.3f}"
    )
    print(
        "  Average number of repeated items: "
        f"{np.mean([len(items) for items in repeated_baskets]):.3f}"
    )
    print(
        "  Average number of new items: "
        f"{np.mean([len(items) for items in new_item_baskets]):.3f}"
    )


def product_indexes_to_ids(
    product_indexes: list[int],
    index_to_product: dict[int, int],
) -> list[int]:
    """Convert internal product indexes back to original Instacart IDs."""
    return [index_to_product[item] for item in product_indexes if item in index_to_product]


def print_recommendation_examples(
    test: pd.DataFrame,
    global_popularity: list[list[int]],
    user_wise_popularity: list[list[int]],
    lstm: list[list[int]],
    lstm_repeat: list[list[int]],
    index_to_product: dict[int, int],
    number_of_examples: int = 3,
) -> None:
    """Print baseline and model Top-10 product IDs for direct comparison."""
    print("Top-10 recommendation comparison for first 3 test samples")
    for index in range(min(number_of_examples, len(test))):
        row = test.iloc[index]
        global_ids = product_indexes_to_ids(global_popularity[index], index_to_product)
        user_wise_ids = product_indexes_to_ids(user_wise_popularity[index], index_to_product)
        lstm_ids = product_indexes_to_ids(lstm[index], index_to_product)
        lstm_repeat_ids = product_indexes_to_ids(lstm_repeat[index], index_to_product)
        print(f"Sample {index + 1}, user_id={row['user_id']}")
        print(f"  Actual basket: {parse_list(row['target_basket'])}")
        print(f"  Global Popularity Top-10:    {global_ids}")
        print(f"  User-wise Popularity Top-10: {user_wise_ids}")
        print(f"  LSTM Top-10:                 {lstm_ids}")
        print(f"  LSTM + Repeat Signal Top-10: {lstm_repeat_ids}")

    identical_count = sum(
        global_items == lstm_items
        for global_items, lstm_items in zip(global_popularity, lstm)
    )
    print(
        "Identical Global Popularity/LSTM recommendation lists: "
        f"{identical_count:,}/{len(lstm):,}"
    )


def load_data(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load basket samples, creating them first when necessary."""
    print("Loading data")
    train_path = output_dir / "train_basket_samples_small.csv"
    test_path = output_dir / "test_basket_samples_small.csv"
    required_columns = {"user_id", "input_sequence", "full_purchase_history", "target_basket"}

    should_preprocess = not train_path.exists() or not test_path.exists()
    if not should_preprocess:
        train_columns = set(pd.read_csv(train_path, nrows=0).columns)
        test_columns = set(pd.read_csv(test_path, nrows=0).columns)
        should_preprocess = (
            not required_columns.issubset(train_columns)
            or not required_columns.issubset(test_columns)
        )

    if should_preprocess:
        print("Sample files are missing or old format; running preprocessing")
        preprocess(output_dir=output_dir)

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return train, test


def save_training_loss(losses: list[float], output_dir: Path) -> None:
    """Save epoch losses as CSV and a simple Matplotlib curve."""
    loss_table = pd.DataFrame(
        {"epoch": list(range(1, len(losses) + 1)), "loss": losses}
    )
    loss_table.to_csv(output_dir / "training_loss.csv", index=False)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as error:
        if error.name == "matplotlib":
            raise SystemExit(
                "Matplotlib is not installed. Please run: "
                "py -m pip install -r requirements.txt"
            ) from error
        raise

    plt.figure(figsize=(6, 4))
    plt.plot(loss_table["epoch"], loss_table["loss"], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("LSTM Training Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "training_loss.png", dpi=150)
    plt.close()


def save_model_artifacts(
    model: nn.Module,
    product_to_index: dict[int, int],
    index_to_product: dict[int, int],
    config: dict[str, Any],
    output_dir: Path,
) -> None:
    """Save trained model, product mappings, and model configuration."""
    torch.save(model.state_dict(), output_dir / "lstm_model.pt")

    with (output_dir / "product_to_index.pkl").open("wb") as file:
        pickle.dump(product_to_index, file)
    with (output_dir / "index_to_product.pkl").open("wb") as file:
        pickle.dump(index_to_product, file)

    with (output_dir / "model_config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a next-basket LSTM recommender.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--embedding-dim", type=int, default=EMBEDDING_DIM)
    parser.add_argument("--hidden-dim", type=int, default=HIDDEN_DIM)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--repeat-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    train, test = load_data(output_dir)
    if train.empty or test.empty:
        raise ValueError("Basket sample files do not contain enough train/test data.")

    product_to_index = build_product_mapping(train)
    index_to_product = {
        index: product_id for product_id, index in product_to_index.items()
    }
    num_products = len(product_to_index) + 1
    analyze_unseen_test_products(test, product_to_index)

    train_dataset = BasketDataset(train, product_to_index)
    test_dataset = BasketDataset(test, product_to_index)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = LSTMBasketRecommender(
        num_products=num_products,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
    ).to(device)
    positive_weights = calculate_positive_weights(train, product_to_index)
    training_losses = train_lstm(
        model,
        train_loader,
        device,
        positive_weights,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
    )

    save_training_loss(training_losses, output_dir)

    model_config = {
        "embedding_dim": args.embedding_dim,
        "hidden_dim": args.hidden_dim,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "top_k": args.top_k,
        "repeat_weight": args.repeat_weight,
        "max_input_length": MAX_INPUT_LENGTH,
        "seed": args.seed,
        "num_products": num_products,
    }
    save_model_artifacts(
        model,
        product_to_index,
        index_to_product,
        model_config,
        output_dir,
    )

    actual_baskets, repeated_baskets, new_item_baskets = build_evaluation_targets(
        test,
        product_to_index,
    )
    print_test_summary(actual_baskets, repeated_baskets, new_item_baskets)

    print("Evaluating Global Popularity")
    global_recommendations = global_popularity_recommendations(
        train,
        len(test),
        product_to_index,
        top_k=args.top_k,
    )
    global_scores = evaluate_baskets(
        global_recommendations,
        actual_baskets,
        repeated_baskets,
        new_item_baskets,
    )

    print("Evaluating User-wise Popularity")
    user_wise_recommendations = user_wise_popularity_recommendations(
        test,
        global_recommendations[0] if global_recommendations else [],
        product_to_index,
        top_k=args.top_k,
    )
    user_wise_scores = evaluate_baskets(
        user_wise_recommendations,
        actual_baskets,
        repeated_baskets,
        new_item_baskets,
    )

    print("Evaluating LSTM")
    print(f"Repeat weight used: {args.repeat_weight}")
    test_histories = [parse_list(history) for history in test["full_purchase_history"]]
    predicted_baskets, repeat_predicted_baskets = lstm_and_repeat_recommendations(
        model,
        test_loader,
        test_histories,
        product_to_index,
        device,
        repeat_weight=args.repeat_weight,
        top_k=args.top_k,
    )
    lstm_scores = evaluate_baskets(
        predicted_baskets,
        actual_baskets,
        repeated_baskets,
        new_item_baskets,
    )

    print("Evaluating LSTM + Repeat Signal")
    lstm_repeat_scores = evaluate_baskets(
        repeat_predicted_baskets,
        actual_baskets,
        repeated_baskets,
        new_item_baskets,
    )

    print_recommendation_examples(
        test,
        global_recommendations,
        user_wise_recommendations,
        predicted_baskets,
        repeat_predicted_baskets,
        index_to_product,
    )

    results = pd.DataFrame(
        [
            {"Model": "Global Popularity", **global_scores},
            {"Model": "User-wise Popularity", **user_wise_scores},
            {"Model": "LSTM", **lstm_scores},
            {"Model": "LSTM + Repeat Signal", **lstm_repeat_scores},
        ],
        columns=[
            "Model",
            "Basket_Recall@10",
            "Basket_HitRate@10",
            "Repeat_Recall@10",
            "Repeat_HitRate@10",
            "NewItem_Recall@10",
            "NewItem_HitRate@10",
        ],
    )

    print("Saving results")
    results.to_csv(output_dir / "results.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
