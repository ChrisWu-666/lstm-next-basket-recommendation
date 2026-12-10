"""Public audit-friendly benchmark dashboard; plots are backed by committed CSVs."""
from pathlib import Path
import json
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError
import pandas as pd
import streamlit as st
from experiment_report import render_experiment_report

st.set_page_config(page_title="Next-Basket Recommendation Lab",page_icon="🧺",layout="wide")
st.title("🧺 Next-Basket Recommendation Lab")
st.caption("Instacart Online Grocery Shopping 2017 · recorded offline benchmarks · no online A/B claim")
historical, phase4, live = st.tabs(["Original MSc LSTM benchmark", "Two-stage reranker · real-data pilot", "Live Top-10 recommendations"])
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
    st.subheader("Where does the improvement come from?")
    st.caption("Exploratory analysis of the same held-out 1,200 users; groups are not a new validation cohort.")
    try:
        groups=pd.read_csv(root/"phase6_segment_ci.csv")
        st.dataframe(groups.style.format({
            "window_popularity_recall":"{:.2%}",
            "two_stage_recall":"{:.2%}",
            "gain_pp":"{:+.2f}",
            "bootstrap_ci_low_pp":"{:+.2f}",
            "bootstrap_ci_high_pp":"{:+.2f}",
        }),hide_index=True,use_container_width=True)
        st.caption("Gain and paired 95% bootstrap interval are percentage points. "
                   "Low-repeat and small-basket intervals span zero; 47 baskets have no known targets.")
    except (OSError,ValueError) as err:
        st.warning(f"Segment analysis unavailable: {err}")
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

with live:
    st.subheader("Live personalized next-basket inference")
    st.caption("This tab makes an actual HTTP request to a separate FastAPI service using the Phase 4 fitted gradient-boosted ranking trees. No training labels are provided to inference.")
    endpoint="https://next-basket-inference-api.onrender.com"
    mode=st.radio("Choose input",["Anonymous Instacart demo user","Provide previous purchase baskets"],horizontal=True)
    if mode=="Anonymous Instacart demo user":
        chosen=st.selectbox("Demo user ID",[1,2,3,4,7,10])
    else:
        st.write("Enter a JSON array of prior baskets, oldest first. Use Instacart product IDs.")
        raw=st.text_area("Historical baskets",'[[196,12427],[196,25133],[196,12427]]',height=100)
    if st.button("Generate live Top-10 recommendations",type="primary"):
        try:
            if mode=="Anonymous Instacart demo user":
                request=Request(f"{endpoint}/recommend/{chosen}",headers={"Accept":"application/json"})
            else:
                baskets=json.loads(raw)
                if not isinstance(baskets,list):
                    raise ValueError("Expected a JSON list of baskets")
                request=Request(f"{endpoint}/recommend",data=json.dumps({"baskets":baskets,"top_k":10}).encode(),
                                headers={"Content-Type":"application/json"},method="POST")
            with st.spinner("Calling the live ranking API…"):
                with urlopen(request,timeout=35) as response:
                    result=json.load(response)
            st.success("Recommendation request completed")
            a,b,d=st.columns(3)
            a.metric("Model version",result["model_version"])
            b.metric("Retrieved candidates",result["candidate_count"])
            d.metric("Model-side latency",f'{result["latency_ms"]:.2f} ms')
            st.dataframe(pd.DataFrame(result["recommendations"]),hide_index=True,use_container_width=True)
            st.download_button("Download recommendations",pd.DataFrame(result["recommendations"]).to_csv(index=False),
                               file_name="next_basket_live_recommendations.csv",mime="text/csv")
        except (ValueError,TypeError,json.JSONDecodeError) as exc:
            st.error(f"Invalid historical basket input: {exc}")
        except (HTTPError,URLError,TimeoutError) as exc:
            st.warning(f"The separate inference API is unavailable or waking from idle: {exc}")
    st.caption("The score is the model's raw additive logit, not a purchase probability. Public demonstration only; no real-time Instacart account is connected.")
    st.markdown("[Open interactive API documentation](https://next-basket-inference-api.onrender.com/docs)")

st.markdown("[Source code and study notes](https://github.com/ChrisWu-666/lstm-next-basket-recommendation)")
