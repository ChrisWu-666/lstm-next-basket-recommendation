"""Streamlit interface for saved Instacart next-basket recommendations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import torch

from inference import load_product_names, load_saved_model, recommend_for_user
from train_eval import LSTMBasketRecommender, parse_list


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PRODUCTS_PATH = PROJECT_ROOT / "data" / "products.csv"
TEST_SAMPLES_PATH = OUTPUT_DIR / "test_basket_samples_small.csv"


@st.cache_resource
def get_model_resources() -> tuple[
    LSTMBasketRecommender,
    dict[int, int],
    dict[int, int],
    dict[str, Any],
]:
    """Load model resources once per Streamlit process."""
    return load_saved_model(OUTPUT_DIR)


@st.cache_data
def get_test_samples() -> pd.DataFrame:
    """Load and validate test samples once."""
    if not TEST_SAMPLES_PATH.exists():
        raise FileNotFoundError(f"Test sample file not found: {TEST_SAMPLES_PATH}")

    samples = pd.read_csv(TEST_SAMPLES_PATH)
    required_columns = {"user_id", "input_sequence", "full_purchase_history"}
    missing_columns = required_columns - set(samples.columns)
    if missing_columns:
        raise ValueError(
            "Test sample file is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    return samples


@st.cache_data
def get_product_names() -> dict[int, str]:
    """Load display names once; names are not used by the model."""
    return load_product_names(PRODUCTS_PATH)


def main() -> None:
    st.set_page_config(
        page_title="Instacart Next Basket Recommendation System",
        layout="wide",
    )
    st.title("Instacart Next Basket Recommendation System")

    try:
        model, product_to_index, index_to_product, config = get_model_resources()
        test_samples = get_test_samples()
        product_names = get_product_names()
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        st.error(str(error))
        st.stop()

    if test_samples.empty:
        st.error(f"Test sample file contains no rows: {TEST_SAMPLES_PATH}")
        st.stop()

    repeat_weight = float(config.get("repeat_weight", 1.0))
    top_k = int(config.get("top_k", 10))
    default_user_id = int(test_samples.iloc[0]["user_id"])

    user_id = int(
        st.number_input(
            "User ID",
            min_value=1,
            value=default_user_id,
            step=1,
        )
    )

    matching_samples = test_samples[test_samples["user_id"] == user_id]
    if matching_samples.empty:
        st.warning(
            f"User ID {user_id} does not exist in the test samples. "
            "Enter a user ID from test_basket_samples_small.csv."
        )
        return

    # Use the final available sample while keeping target_basket out of inference.
    user_sample = matching_samples.iloc[-1]
    full_history = parse_list(user_sample["full_purchase_history"])

    info_columns = st.columns(3)
    info_columns[0].metric("Repeat weight", f"{repeat_weight:g}")
    info_columns[1].metric("Top-K", top_k)
    info_columns[2].metric("Historical products", len(full_history))

    try:
        recommendations = recommend_for_user(
            user_id=user_id,
            model=model,
            product_to_index=product_to_index,
            index_to_product=index_to_product,
            user_sample=user_sample,
            product_names=product_names,
            repeat_weight=repeat_weight,
            top_k=top_k,
            device=torch.device("cpu"),
        )
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        st.error(f"Could not generate recommendations: {error}")
        return

    result_table = pd.DataFrame(recommendations).rename(
        columns={
            "rank": "Rank",
            "product_id": "Product ID",
            "product_name": "Product Name",
            "final_score": "Final Score",
        }
    )
    st.subheader("LSTM + Repeat Signal Top-10")
    st.dataframe(
        result_table[["Rank", "Product ID", "Product Name", "Final Score"]],
        hide_index=True,
        use_container_width=True,
        column_config={"Final Score": st.column_config.NumberColumn(format="%.4f")},
    )


if __name__ == "__main__":
    main()
