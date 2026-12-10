"""Public audit-friendly benchmark dashboard; plots are backed by committed CSVs."""
from pathlib import Path
import pandas as pd
import streamlit as st
from experiment_report import render_experiment_report

st.set_page_config(page_title="Next-Basket Recommendation Lab",page_icon="🧺",layout="wide")
st.title("🧺 Next-Basket Recommendation Lab")
st.caption("Instacart Online Grocery Shopping 2017 · recorded offline benchmarks · no online A/B claim")
historical, phase4 = st.tabs(["Original MSc LSTM benchmark", "Two-stage reranker · real-data pilot"])
with historical:
    render_experiment_report()
    st.divider()
    st.subheader("Original model architecture")
    st.write("Product Embedding (64) → LSTM (128) → multi-item logits → repetition-aware Top-10.")
    st.info("The original MSc experiment and Phase 4 use different user cohorts and candidate catalogs. Their metrics must not be compared as causal improvement.")
with phase4:
    st.subheader("Stage 1: Candidate retrieval → Stage 2: Learned ranking")
    st.caption("Same 1,200 chronological test baskets as the matched-history Flat/Basket LSTM pilot; train-only 3,000 product vocabulary and 50 retrieved items per user.")
    root=Path(__file__).resolve().parents[1]/"outputs"
    try:
        scores=pd.read_csv(root/"phase4_test_metrics.csv")
        ci=pd.read_csv(root/"phase4_paired_ci.csv")
    except (OSError, ValueError) as err:
        st.error(f"Phase 4 data unavailable: {err}")
        st.stop()
    x,y,z=st.columns(3)
    x.metric("Held-out users", "1,200")
    y.metric("Training catalog", "3,000")
    z.metric("Retrieval candidates", "50")
    st.bar_chart(scores.set_index("Method")[["FullBasket_Recall@10"]])
    st.dataframe(scores.style.format({col:"{:.2%}" for col in scores.columns if col!="Method"}),
                 hide_index=True,use_container_width=True)
    baseline=float(scores.loc[scores.Method=="Window-matched Popularity","FullBasket_Recall@10"].iloc[0])
    learned=float(scores.loc[scores.Method=="Two-stage HGB Reranker","FullBasket_Recall@10"].iloc[0])
    st.metric("Learned reranker – matched-window popularity",f"+{(learned-baseline)*100:.2f} pp")
    st.caption("Paired 5,000-resample bootstrap 95% confidence intervals on this fixed test cohort.")
    st.dataframe(ci.style.format({"recall_difference_pp":"{:+.2f}","ci_low_pp":"{:+.2f}","ci_high_pp":"{:+.2f}"}),
                 hide_index=True,use_container_width=True)
    st.info("The learned second stage is scikit-learn HistGradientBoostingClassifier, NOT an LSTM; trained on 1,200 training examples with 15 historical/global features. Three seeds: Recall@10 31.07%, 30.83%, 30.98%.")
    with st.expander("Evaluation scope and limitations"):
        st.markdown("""
        - Held-out **full-basket** Recall@10 counts products missing from the train vocabulary as misses.
        - Train-only candidate catalog covers 70.96% of true held-out product events.
        - Retrieving 50 items yields a 44.01% FullBasket Recall@50 candidate ceiling before ranking.
        - Same 1,200 eligible users, 18,085 train events and 1,200 validation baskets; users are shared across temporal splits.
        - Single first-eligible-user cohort, limited training samples and only three random seeds: do not extrapolate to production.
        - Model performance is offline; no online CTR/sales uplift or latency benchmark.
        """)
    st.markdown("[Complete Phase 4 experimental report](https://github.com/ChrisWu-666/lstm-next-basket-recommendation/blob/main/lstm-next-basket-recommendation/reports/2026-12-10-two-stage-real-data-pilot.md)")
st.markdown("[Source code and study notes](https://github.com/ChrisWu-666/lstm-next-basket-recommendation)")
