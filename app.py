import pickle
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Diabetes Type Predictor", page_icon="🩺", layout="centered")

# The inputs shown on screen. Other model features are filled with defaults.
KEY_FEATURES = ["age", "bmi", "hba1c_percent", "fasting_glucose_mg_dl",
                "two_hour_glucose_mg_dl", "family_history_diabetes", "pregnancy_status"]

# Default category for reference: the first of these that exists in the data
PREFERRED = ["No", "Never", "Not Applicable", "Not Pregnant", "Lightly Active",
             "Moderately Active", "Female", "White"]


@st.cache_resource
def load_artifacts():
    with open("diabetes_preprocessor.pkl", "rb") as f:
        artifacts = pickle.load(f)
    model = tf.keras.models.load_model("diabetes_model.keras")
    return artifacts, model


st.title("🩺 Diabetes Type Prediction")
st.markdown("The fields are pre-filled with reference values. Change them to match the patient.")

try:
    art, model = load_artifacts()
except Exception as e:
    st.error(f"Could not load the model files. Train the model first.\n\n`{e}`")
    st.stop()


def label(col):
    return col.replace("_", " ").capitalize()


def default_for(col):
    if col in art.get("defaults", {}):
        return art["defaults"][col]
    if col in art["num_cols"]:
        return art["medians"][col]
    options = art["options"][col]
    return next((p for p in PREFERRED if p in options), options[0])


all_cols = art["num_cols"] + art["cat_cols"]
shown = [c for c in KEY_FEATURES if c in all_cols] if len(all_cols) > 7 else all_cols

with st.form("patient_form"):
    values = {c: default_for(c) for c in all_cols}
    cols = st.columns(2)
    for i, c in enumerate(shown):
        box = cols[i % 2]
        if c in art["num_cols"]:
            values[c] = box.number_input(label(c), min_value=0.0, value=round(float(values[c]), 2))
        else:
            options = art["options"][c]
            values[c] = box.selectbox(label(c), options, index=options.index(values[c]))

    submitted = st.form_submit_button("🔍 Predict", use_container_width=True)

if submitted:
    row = pd.DataFrame([values])
    row[art["num_cols"]] = row[art["num_cols"]].astype(float)

    X = art["preprocessor"].transform(row)
    probs = model.predict(X, verbose=0)[0]
    best = int(np.argmax(probs))

    st.divider()
    st.subheader("Result")
    st.metric("Predicted diabetes type", art["classes"][best])
    st.bar_chart(pd.DataFrame({"Probability": probs}, index=art["classes"]))

hidden = [c for c in all_cols if c not in shown]
if hidden:
    with st.expander(f"Default values used for the other {len(hidden)} features"):
        st.table(pd.DataFrame({"Value": [str(default_for(c)) for c in hidden]},
                              index=[label(c) for c in hidden]))

st.divider()
st.caption("For learning purposes only. This is not a medical diagnosis.")
