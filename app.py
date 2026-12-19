"""Streamlit app: enter customer details, get churn probability.

Run: streamlit run app.py   (after running python src/train.py)
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")
st.title("📉 Customer Churn Predictor")

model_path = ROOT / "models" / "churn_model.joblib"
meta_path = ROOT / "models" / "meta.json"
if not model_path.exists():
    st.error("Model not found. Run `python src/train.py` first.")
    st.stop()


@st.cache_resource
def load():
    return joblib.load(model_path), json.loads(meta_path.read_text())


model, meta = load()
st.caption(f"Model: {meta['best_model']}")

left, right = st.columns([2, 1])
inputs = {}
with left:
    cols = st.columns(3)
    i = 0
    for col in meta["columns"]:
        target = cols[i % 3]
        i += 1
        if col in meta["categories"]:
            inputs[col] = target.selectbox(col, meta["categories"][col])
        else:
            lo, hi, med = meta["ranges"][col]
            if lo == 0 and hi == 1:
                inputs[col] = target.selectbox(col, [0, 1])
            elif float(hi - lo) <= 200 and float(lo).is_integer() and float(hi).is_integer():
                inputs[col] = target.slider(col, int(lo), int(hi), int(med))
            else:
                inputs[col] = target.number_input(col, float(lo), float(hi) * 2, float(med))

with right:
    st.subheader("Prediction")
    if st.button("Predict churn risk", type="primary"):
        row = pd.DataFrame([inputs])[meta["columns"]]
        prob = float(model.predict_proba(row)[0, 1])
        st.metric("Churn probability", f"{prob:.1%}")
        st.progress(min(max(prob, 0.0), 1.0))
        if prob >= 0.6:
            st.error("High risk: consider a retention offer or a contract upgrade.")
        elif prob >= 0.3:
            st.warning("Medium risk: monitor and engage proactively.")
        else:
            st.success("Low risk.")

fi = ROOT / "reports" / "feature_importance.png"
if fi.exists():
    st.divider()
    st.subheader("What drives churn?")
    st.image(str(fi))
