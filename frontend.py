import streamlit as st
import pandas as pd
import requests
import plotly.express as px  # Changed from pl to px (common convention)

st.set_page_config(page_title="Sales Forecast", layout="wide")
st.title("📈 Sales Forecasting Dashboard")

tab1, tab2, tab3 = st.tabs(["Forecasting", "Inventory", "Sentiment"])

# ---------------------- TAB 1: FORECASTING ----------------------
with tab1:
    st.header("🔮 Future Forecasting")

    prdid = st.text_input("Enter the Product ID:")

    submit = st.button("Get the Forecast")

    if submit:
        res = requests.get(f"http://127.0.0.1:8000/forecast/{prdid}")
        if res.status_code == 200:
            df = pd.DataFrame(res.json())
            st.success("✅ Data loaded successfully! Forecast below:")

            fig = px.line(df, x="ds", y="yhat", title="📊 Next 30 Days Forecast")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.error("❌ Failed to retrieve forecast. Check Product ID or backend.")
