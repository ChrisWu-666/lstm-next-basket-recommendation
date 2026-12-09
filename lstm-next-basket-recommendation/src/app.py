"""Streamlit interface for saved Instacart next-basket recommendations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import torch

from inference import load_product_names, load_saved_model, recommend_for_user
from train_eval import LSTMBasketRecommender, parse_list
from experiment_report import render_experiment_report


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
        page_title="Next-Basket Recommendation Lab",
        layout="wide",
    )
    st.title("Next-Basket Recommendation Lab")
    st.caption("Instacart 2017 · PyTorch LSTM · historical repeat ranking · honest benchmark comparisons")
    benchmark_tab, recommendation_tab = st.tabs(
        ["Benchmark & diagnostics", "Live user recommendations"]
    )
    with benchmark_tab:
        render_experiment_report()
    with recommendation_tab:
        render_live_recommendations()


def render_live_recommendations() -> None:
    st.subheader("User-level Top-10 inference")
    st.caption("Live inference requires a locally trained model, product mappings and Instacart test sample files.")
    try:
        model, product_to_index, index_to_product, config = get_model_resources()
        test_samples = get_test_samples()
        product_names = get_product_names()
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        st.info("The benchmark tab works without any large generated artifacts.")
        st.warning("Live prediction is unavailable until you train the model locally and provide the saved files. " + str(error))
        st.code("python src/preprocess.py\npython src/train_eval.py\nstreamlit run src/app.py",language="bash")
        return

    if test_samples.empty:
        st.error(f"Test sample file contains no rows: {TEST_SAMPLES_PATH}")
        return

    repeat_weight = st.slider("Repeat-score weight",min_value=0.0,max_value=4.0,
                               value=float(config.get("repeat_weight",1.0)),step=0.25,
                               help="Adjusts the ranking score; changing this slider is not a re-trained or re-evaluated model.")
    top_k = int(config.get("top_k", 10))
    default_user_id = int(test_samples.iloc[0]["user_id"])
    user_id = int(st.number_input("User ID",min_value=1,value=default_user_id,step=1))
    matching_samples = test_samples[test_samples["user_id"] == user_id]
    if matching_samples.empty:
        st.warning("This user is not present in the held-out samples. Choose an ID in the test sample file.")
        return
    user_sample=matching_samples.iloc[-1]
    full_history=parse_list(user_sample["full_purchase_history"])
    a,b,c=st.columns(3)
    a.metric("Repeat weight",f"{repeat_weight:g}")
    b.metric("Top-K",top_k)
    c.metric("Historical product events",len(full_history))
    try:
        recommendations=recommend_for_user(
            user_id=user_id,model=model,product_to_index=product_to_index,
            index_to_product=index_to_product,user_sample=user_sample,
            product_names=product_names,repeat_weight=repeat_weight,
            top_k=top_k,device=torch.device("cpu"),
        )
    except (KeyError,TypeError,ValueError,RuntimeError) as error:
        st.error(f"Recommendation generation failed: {error}")
        return
    table=pd.DataFrame(recommendations).rename(columns={
        "rank":"Rank","product_id":"Product ID","product_name":"Product Name",
        "lstm_score":"LSTM Score","repeat_score":"Repeat Score","final_score":"Final Score",
    })
    st.subheader("LSTM + Repeat Top-10")
    st.dataframe(table[["Rank","Product ID","Product Name","LSTM Score","Repeat Score","Final Score"]],
                 hide_index=True,use_container_width=True)
    st.caption("Final Score = LSTM Score + Repeat weight × Repeat Score. These scores are not calibrated probabilities.")
    st.download_button("Download this user's recommendations",table.to_csv(index=False).encode("utf-8"),
                       file_name="next_basket_recommendations.csv",mime="text/csv")
    if "target_basket" in user_sample and pd.notna(user_sample["target_basket"]):
        with st.expander("Offline evaluation only · actual held-out basket"):
            actual=set(parse_list(user_sample["target_basket"]))
            predicted=set(table["Product ID"])
            overlap=actual&predicted
            st.metric("Individual basket recall",f"{len(overlap)/len(actual):.2%}" if actual else "N/A")
            st.caption(f"Predicted items in actual basket: {len(overlap)} of {len(actual)}. "
                       "The target is for retrospective validation only, never model input.")


if __name__ == "__main__":
    main()
