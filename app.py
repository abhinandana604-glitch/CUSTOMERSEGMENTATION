"""Simple Streamlit interface: enter a customer's income and spending score, get the segment.
Run:  streamlit run app.py
"""
import joblib, pandas as pd, streamlit as st

st.set_page_config(page_title="Customer Segmentation", page_icon="🛍️")
st.title("Customer Segmentation")
st.write("Enter a customer's details to see which segment they belong to.")

km, scaler = joblib.load("models/kmeans_model.pkl"), joblib.load("models/scaler.pkl")
seg = pd.read_csv("data/segmented_customers.csv")
names = seg.drop_duplicates("Cluster").set_index("Cluster")["Segment"].to_dict()

income = st.slider("Annual income (k$)", 10, 140, 60)
spend = st.slider("Spending score (1-100)", 1, 100, 50)
if st.button("Find segment"):
    c = int(km.predict(scaler.transform(pd.DataFrame([[income, spend]], columns=["Annual Income (k$)", "Spending Score (1-100)"])))[0])
    st.success(f"Segment: {names[c]} (cluster {c})")
st.image("results/charts/clusters_income_spending.png", caption="All customers by segment")
