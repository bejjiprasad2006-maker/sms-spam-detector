"""Streamlit app for real-time SMS spam prediction.

Run:
    streamlit run app.py
"""

from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from src.text_utils import clean_text


MODEL_PATH = Path("models") / "spam_detector_pipeline.joblib"


@st.cache_resource
def load_model(model_updated_at: float):
    return joblib.load(MODEL_PATH)


def get_feature_direction(model_pipeline):
    """Return feature weights where positive values mean more spam-like."""
    model_step = model_pipeline.named_steps["model"]

    if isinstance(model_step, MultinomialNB):
        classes = list(model_step.classes_)
        spam_index = classes.index("spam")
        ham_index = classes.index("ham")
        return model_step.feature_log_prob_[spam_index] - model_step.feature_log_prob_[ham_index]

    if isinstance(model_step, LogisticRegression):
        coef = model_step.coef_[0]
        return coef if list(model_step.classes_)[1] == "spam" else -coef

    if isinstance(model_step, CalibratedClassifierCV):
        coefficient_sets = [
            calibrated.estimator.coef_[0]
            for calibrated in model_step.calibrated_classifiers_
        ]
        return np.mean(coefficient_sets, axis=0)

    return None


def explain_message(model_pipeline, cleaned_message: str, prediction: str, top_n: int = 5):
    vectorizer = model_pipeline.named_steps["tfidf"]
    feature_direction = get_feature_direction(model_pipeline)

    if feature_direction is None:
        return []

    vector = vectorizer.transform([cleaned_message]).tocoo()
    feature_names = vectorizer.get_feature_names_out()
    contributions = []

    for feature_index, tfidf_value in zip(vector.col, vector.data):
        contribution = float(tfidf_value * feature_direction[feature_index])
        if prediction == "spam" and contribution > 0:
            contributions.append((feature_names[feature_index], contribution))
        elif prediction == "ham" and contribution < 0:
            contributions.append((feature_names[feature_index], abs(contribution)))

    contributions.sort(key=lambda item: item[1], reverse=True)
    return contributions[:top_n]


st.set_page_config(page_title="SMS Spam Detector", layout="centered")

st.title("SMS Spam Detector")
st.caption("NLP + TF-IDF + Machine Learning")

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python train_model.py` first.")
    st.stop()

model = load_model(MODEL_PATH.stat().st_mtime)

message = st.text_area(
    "Enter an SMS message",
    placeholder="Example: Congratulations! You won a free prize. Claim now...",
    height=140,
)

if st.button("Predict", type="primary"):
    cleaned_message = clean_text(message)

    if not cleaned_message:
        st.warning("Please enter a message first.")
        st.stop()

    prediction = model.predict([cleaned_message])[0]

    if hasattr(model.named_steps["model"], "predict_proba"):
        probabilities = model.predict_proba([cleaned_message])[0]
        labels = model.named_steps["model"].classes_
        confidence = float(probabilities[list(labels).index(prediction)])
        st.metric("Confidence", f"{confidence * 100:.2f}%")

    if prediction == "spam":
        st.error("Prediction: Spam")
    else:
        st.success("Prediction: Not spam")

    explanation = explain_message(model, cleaned_message, prediction)
    if explanation:
        st.subheader("Top words influencing this prediction")
        for word, score in explanation:
            st.write(f"- {word}: {score:.4f}")

with st.expander("Try sample messages"):
    st.write("Spam: WINNER!! You have won a free ticket. Call now to claim.")
    st.write("Ham: Hey, are we still meeting at 6 today?")
