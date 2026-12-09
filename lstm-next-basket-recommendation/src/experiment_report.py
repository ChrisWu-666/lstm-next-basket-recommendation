"""Reproducible visualization of published next-basket experiments (no raw data required).

This is a report of saved evaluation outputs, not live inference.
"""
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
METRICS = {
    "Basket_Recall@10": "Basket Recall@10",
    "Basket_HitRate@10": "Basket HitRate@10",
    "Repeat_Recall@10": "Repeat Recall@10",
    "Repeat_HitRate@10": "Repeat HitRate@10",
    "NewItem_Recall@10": "New-item Recall@10",
    "NewItem_HitRate@10": "New-item HitRate@10",
}

def read_experiment_results(output_dir: Path = OUT) -> pd.DataFrame:
    frame = pd.read_csv(output_dir / "results.csv")
    expected = {"Model", *METRICS}
    if not expected.issubset(frame.columns):
        raise ValueError("results.csv is missing required evaluation columns")
    if frame["Model"].duplicated().any():
        raise ValueError("results.csv contains duplicate model names")
    if not frame[list(METRICS)].apply(lambda column: column.between(0, 1).all()).all():
        raise ValueError("Evaluation scores must be in [0, 1]")
    return frame

def render_experiment_report() -> None:
    st.subheader("Model benchmark · held-out next baskets")
    st.caption("Saved offline evaluations on 19,992 final-basket test samples. No live model is required to explore this report.")
    try:
        d = read_experiment_results()
    except (OSError, ValueError) as exc:
        st.error(f"Experiment results unavailable: {exc}")
        return
    left, mid, right = st.columns(3)
    left.metric("Test baskets", "19,992")
    mid.metric("Methods compared", len(d))
    best = d.loc[d["Basket_Recall@10"].idxmax()]
    right.metric("Best Basket Recall@10", f"{best['Basket_Recall@10']:.2%}",
                 help=str(best["Model"]))
    outcome = st.selectbox("Evaluation metric", list(METRICS), format_func=lambda x: METRICS[x], key="benchmark_metric")
    chart = d.set_index("Model")[[outcome]].sort_values(outcome)
    st.bar_chart(chart)
    st.caption("These are aggregate results from outputs/results.csv, not a new experiment or a random online A/B test.")
    st.markdown("**All metrics**")
    st.dataframe(d.style.format({k: "{:.2%}" for k in METRICS}),hide_index=True,use_container_width=True)
    st.download_button("Download benchmark CSV",d.to_csv(index=False).encode("utf-8"),
                       file_name="basket_model_comparison.csv",mime="text/csv")
    compare = d.set_index("Model")
    if "LSTM" in compare.index and "LSTM + Repeat Signal" in compare.index:
        raw = compare.loc["LSTM", "Basket_Recall@10"]
        enhanced = compare.loc["LSTM + Repeat Signal", "Basket_Recall@10"]
        st.info(f"Repeat re-ranking improves the LSTM's Basket Recall@10 from {raw:.2%} to {enhanced:.2%} "
                f"(+{(enhanced-raw)*100:.2f} percentage points), but does not beat User-wise Popularity.")
    st.subheader("Training diagnostics")
    try:
        loss = pd.read_csv(OUT / "training_loss.csv")
        st.line_chart(loss.set_index("epoch")["loss"])
        st.caption("Training loss decreases across three recorded epochs. This alone does not establish generalization or convergence.")
    except OSError:
        st.warning("Training-loss artifact not found.")
    with st.expander("Why the simple baseline wins"):
        st.markdown("""
        The User-wise Popularity baseline simply recommends the user's most frequently purchased goods.
        Because grocery baskets contain many repeat purchases, this is a strong baseline.
        The present LSTM takes only the last 20 **products** (flattened from baskets), while the
        repeat baseline counts the user's **full historical purchases**. This creates an information
        asymmetry. The LSTM also has only three training epochs and predicts among nearly 20,000
        product categories. These are plausible explanations, not experimentally proven causes.

        **Next controlled experiments:** preserve basket boundaries, extend/compare history windows,
        tune the loss and repeat weight using a validation set, test more epochs with early stopping,
        and compare an LSTM + repeat model against User-wise Popularity and a repeat-aware non-neural
        hybrid. Do not describe unexecuted changes as measured improvements.
        """)
    with st.expander("Evaluation definitions & limitations"):
        st.markdown("""
        - **Basket Recall@10:** mean proportion of known next-basket items recovered in ten predictions.
        - **Basket HitRate@10:** fraction of test baskets with at least one correct recommendation.
        - **Repeat/New-item metrics:** computed only for baskets that contain the respective type.
        - **Unknown products:** test target items absent from the training vocabulary are excluded from scoring.
        - **User split:** each user's final available next-basket example is held out;
          earlier examples from the same user can be in training. This is not a user-disjoint split.
        - **Model availability:** this repository does not commit the trained weight file or full dataset.
        - **Important:** no online conversion uplift, production latency benchmark, or validated superior LSTM performance is claimed.
        """)
