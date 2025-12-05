import streamlit as st
import pandas as pd
from app.forecast_engine import predict_default, forecast_liquidity
from app.ollama_agent import ask_ollama

st.set_page_config(page_title="Bank Forecast AI", layout="wide")
st.title("🏦 AI-Driven Loan Default & Liquidity Forecast Assistant")

tab1, tab2, tab3 = st.tabs(["📊 Loan Default Risk", "💧 Liquidity Forecast", "💬 Chat Assistant"])

with tab1:
    st.subheader("Loan Default Prediction")
    df = pd.read_csv("data/loans.csv")
    preds = predict_default(df.copy())
    st.dataframe(preds.head(20))

    if st.button("Explain Top Risks"):
        with st.spinner("Generating explanation..."):
         summary = ask_ollama("Summarize reasons behind high default probabilities in the loan data,")
        st.write(summary)

with tab2:
    st.subheader("Branch Liquidity Forecast (Next 7 Days)")
    df = pd.read_csv("data/liquidity.csv")
    branches = sorted(df.branch_id.unique())
    branch = st.selectbox("Select Branch", branches)
    result = forecast_liquidity(branch)
    st.line_chart(result.set_index("date"))
    
    if st.button("Explain Forecast Trend"):
        with st.spinner("Generating explanation..."):
          text = ask_ollama(
            f"Summarize liquidity trend for branch {branch}. "
            "Explain if the branch is expected to have surplus or shortage and why.")
        st.write(text)
 
with tab3:
    st.subheader("Ask Banking AI Assistant")
    if "query_submitted" not in st.session_state:
        st.session_state.query_submitted = False
    query = st.text_input(
        "Ask your question:",
        key="query_input",
        on_change=lambda: st.session_state.update(query_submitted=True)
    )
    st.button("Ask")
    if st.session_state.query_submitted and query.strip() != "":
        with st.spinner("Generating answer..."):
            response = ask_ollama(query)
            st.write(response)
        st.session_state.query_submitted = False 