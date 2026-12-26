from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Same column order as used in training
FEATURES = ["pclass", "sex", "age", "fare"]
MODEL_PATH = Path(__file__).parent / "model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Titanic Survival Predictor")
st.write("Choose passenger details and press Predict.")

try:
    model = load_model()
except FileNotFoundError:
    st.error("The model file (model.joblib) is missing.")
    st.stop()
except Exception:
    st.error("The model could not be loaded. Check the package versions in requirements.txt.")
    st.stop()

pclass = st.selectbox("Ticket class", [1, 2, 3])
sex = st.radio("Sex", ["female", "male"], horizontal=True)
age = st.slider("Age (years)", 1, 80, 30)
fare = st.slider("Fare paid (British pounds)", 0, 520, 30)

if st.button("Predict"):
    row = pd.DataFrame([[pclass, int(sex == "female"), age, fare]], columns=FEATURES)
    chance = model.predict_proba(row)[0][1]
    st.metric("Estimated chance of survival", f"{chance:.0%}")
    st.progress(float(chance))

st.caption("Decision tree trained on historical Titanic data. Educational example, not advice.")
