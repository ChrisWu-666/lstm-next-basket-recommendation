"""Create user-specific next-basket samples from the Instacart dataset."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pandas as pd


MAX_INPUT_LENGTH = 20
MAX_USERS = 20_000
MIN_PRODUCT_FREQUENCY = 10


def unzip_dataset(zip_path: Path, data_dir: Path) -> None:
    """Extract the required CSV files when they are not already available."""
    expected_files = [
        data_dir / "orders.csv",
        data_dir / "order_products__prior.csv",
        data_dir / "products.csv",
    ]
    if all(path.exists() for path in expected_files):
        return

    if not zip_path.exists():
        raise FileNotFoundError(f"Dataset zip not found: {zip_path}")

    data_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(data_dir)


def load_instacart(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read only the columns needed for next-basket recommendation."""
    orders = pd.read_csv(
        data_dir / "orders.csv",
        usecols=["order_id", "user_id", "order_number"],
    )
    order_products = pd.read_csv(
        data_dir / "order_products__prior.csv",
        usecols=["order_id", "product_id", "add_to_cart_order"],
    )
    return orders, order_products


def build_user_baskets(
    orders: pd.DataFrame,
    order_products: pd.DataFrame,
    max_users: int = MAX_USERS,
    min_product_frequency: int = MIN_PRODUCT_FREQUENCY,
) -> pd.DataFrame:
    """Merge orders and products, then keep chronological baskets per user."""
    print("Building user baskets")

    # Instacart user_id is the customer ID used to construct each history.
    selected_users = sorted(orders["user_id"].unique())[:max_users]
    selected_orders = orders[orders["user_id"].isin(selected_users)]

    merged = order_products.merge(
        selected_orders[["order_id", "user_id", "order_number"]],
        on="order_id",
        how="inner",
    )
    merged = merged[
        ["user_id", "order_id", "order_number", "product_id", "add_to_cart_order"]
    ]

    product_counts = merged["product_id"].value_counts()
    frequent_products = product_counts[product_counts >= min_product_frequency].index
    merged = merged[merged["product_id"].isin(frequent_products)]

    # order_number gives basket chronology; add_to_cart_order gives item order.
    merged = merged.sort_values(
        ["user_id", "order_number", "add_to_cart_order"],
        kind="stable",
    )

    baskets = (
        merged.groupby(
            ["user_id", "order_id", "order_number"],
            sort=False,
        )["product_id"]
        .apply(list)
        .reset_index(name="basket")
    )
    return baskets.sort_values(["user_id", "order_number"], kind="stable")


def create_next_basket_samples(
    baskets: pd.DataFrame,
    max_input_length: int = MAX_INPUT_LENGTH,
) -> pd.DataFrame:
    """Use previous orders as input and the next complete order as target."""
    print("Creating next-basket samples")
    rows: list[dict[str, object]] = []

    for user_id, user_orders in baskets.groupby("user_id", sort=False):
        ordered_baskets = user_orders.sort_values("order_number")["basket"].tolist()
        if len(ordered_baskets) < 2:
            continue

        purchase_history: list[int] = []
        for next_order_index in range(1, len(ordered_baskets)):
            purchase_history.extend(ordered_baskets[next_order_index - 1])

            # full_purchase_history contains only orders before the target basket.
            # It is used later for repeat/popularity signals, not as LSTM input.
            full_purchase_history = purchase_history.copy()

            # Keep the customer's most recent products and left-pad short histories.
            input_sequence = purchase_history[-max_input_length:]
            input_sequence = [0] * (max_input_length - len(input_sequence)) + input_sequence

            rows.append(
                {
                    "user_id": user_id,
                    "input_sequence": input_sequence,
                    "full_purchase_history": full_purchase_history,
                    "target_basket": ordered_baskets[next_order_index],
                    "sample_order": next_order_index,
                }
            )

    return pd.DataFrame(rows)


def split_train_test(samples: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use each user's final next-basket sample for testing."""
    if samples.empty:
        columns = ["user_id", "input_sequence", "full_purchase_history", "target_basket"]
        empty = pd.DataFrame(columns=columns)
        return empty.copy(), empty.copy()

    last_sample_index = samples.groupby("user_id")["sample_order"].idxmax()
    test = samples.loc[last_sample_index].copy()
    train = samples.drop(index=last_sample_index).copy()

    columns = ["user_id", "input_sequence", "full_purchase_history", "target_basket"]
    return train[columns].reset_index(drop=True), test[columns].reset_index(drop=True)


def preprocess(
    zip_path: Path = Path("data/instacart.zip"),
    data_dir: Path = Path("data"),
    output_dir: Path = Path("outputs"),
    max_users: int = MAX_USERS,
    min_product_frequency: int = MIN_PRODUCT_FREQUENCY,
    max_input_length: int = MAX_INPUT_LENGTH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run preprocessing and save the small next-basket sample files."""
    print("Loading data")
    unzip_dataset(zip_path, data_dir)
    orders, order_products = load_instacart(data_dir)

    baskets = build_user_baskets(
        orders,
        order_products,
        max_users=max_users,
        min_product_frequency=min_product_frequency,
    )
    samples = create_next_basket_samples(baskets, max_input_length=max_input_length)
    train, test = split_train_test(samples)

    output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(output_dir / "train_basket_samples_small.csv", index=False)
    test.to_csv(output_dir / "test_basket_samples_small.csv", index=False)

    print(f"Users with baskets: {baskets['user_id'].nunique():,}")
    print(f"Training samples: {len(train):,}")
    print(f"Test samples: {len(test):,}")
    return train, test


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create Instacart next-basket samples.")
    parser.add_argument("--zip-path", type=Path, default=Path("data/instacart.zip"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--max-users", type=int, default=MAX_USERS)
    parser.add_argument("--min-product-frequency", type=int, default=MIN_PRODUCT_FREQUENCY)
    parser.add_argument("--max-input-length", type=int, default=MAX_INPUT_LENGTH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    preprocess(
        zip_path=args.zip_path,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_users=args.max_users,
        min_product_frequency=args.min_product_frequency,
        max_input_length=args.max_input_length,
    )


if __name__ == "__main__":
    main()
