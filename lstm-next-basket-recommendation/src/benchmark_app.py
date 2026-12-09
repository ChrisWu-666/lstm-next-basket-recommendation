"""Public benchmark-only Streamlit app (no raw Instacart or model weights required)."""
import streamlit as st
from experiment_report import render_experiment_report

st.set_page_config(page_title="Next-Basket Recommendation Lab",page_icon="🧺",layout="wide")
st.title("🧺 Next-Basket Recommendation Lab")
st.caption("MSc recommender-system portfolio · observed offline evaluation · Instacart Online Grocery Shopping 2017")
render_experiment_report()
st.divider()
st.subheader("Model architecture")
a,b,c=st.columns(3)
with a:
    st.markdown("**Input**")
    st.write("Products from the user's prior orders, kept in chronological order and padded to the latest 20 product events.")
with b:
    st.markdown("**Neural baseline**")
    st.write("Product Embedding (64) → LSTM (hidden 128) → per-item logits → weighted multi-label BCE.")
with c:
    st.markdown("**Personalized reranking**")
    st.write("Score = LSTM logit + repeat weight × normalized historical item frequency, followed by Top-10.")
st.info("An optional BasketAwareLSTM prototype has been added to the source code, but it has not been trained or evaluated on the published experiment dataset.")
st.markdown("[Full source & reproducibility instructions](https://github.com/ChrisWu-666/lstm-next-basket-recommendation)")
