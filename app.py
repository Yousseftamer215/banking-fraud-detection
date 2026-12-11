import os
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Aqua? Banking Fraud Detection",page_icon="💳",layout="wide")
st.title("💳 Real-Time Banking Fraud Detection")
st.caption("Educational prototype using synthetic transaction data — not a production banking system.")
model_path="artifacts/random_forest.joblib"
if not os.path.exists(model_path):
    st.warning("Train models first by running: python run_project.py")
    st.stop()
model=joblib.load(model_path)
st.subheader("Score a transaction")
with st.form("transaction"):
    c1,c2,c3=st.columns(3)
    amount=c1.number_input("Transaction amount",min_value=0.01,value=120.0)
    hour=c2.slider("Hour",0,23,14)
    day=c3.selectbox("Day of week",list(range(7)))
    distance=c1.number_input("Distance from home (km)",min_value=0.0,value=5.0)
    avg=c2.number_input("Customer average amount",min_value=0.01,value=80.0)
    recent=c3.number_input("Transactions in last 24h",min_value=0,value=2)
    age=c1.number_input("Account age (days)",min_value=1,value=900)
    international=c2.selectbox("International",["No","Yes"])
    trust=c3.slider("Device trust score",0.0,1.0,.8)
    category=c1.selectbox("Merchant category",["grocery","electronics","travel","fuel","fashion","other"])
    channel=c2.selectbox("Channel",["POS","online","mobile"])
    submitted=st.form_submit_button("Score transaction")
if submitted:
    row=pd.DataFrame([{
        "transaction_amount":amount,"hour":hour,"day_of_week":day,
        "merchant_category":category,"channel":channel,
        "distance_from_home_km":distance,"avg_customer_amount":avg,
        "transactions_last_24h":recent,"account_age_days":age,
        "international":int(international=="Yes"),"device_trust_score":trust,
        "amount_to_customer_avg":amount/avg,"is_night":int(0<=hour<=5),
        "is_weekend":int(day in [5,6])
    }])
    risk=float(model.predict_proba(row)[0,1])
    st.metric("Estimated fraud risk",f"{risk:.1%}")
    if risk>=.5: st.error("High risk — send for human review (demo threshold).")
    else: st.success("Lower estimated risk (demo threshold).")
st.divider()
st.subheader("Run artifacts")
if os.path.exists("artifacts/model_metrics.csv"):
    st.dataframe(pd.read_csv("artifacts/model_metrics.csv"),use_container_width=True)
