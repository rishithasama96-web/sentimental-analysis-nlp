import re
import pickle
import gzip
from pathlib import Path

import streamlit as st


st.set_page_config(page_title="IMDb Review Sentiment", page_icon="🎬", layout="centered")

MODEL_PATH = Path(__file__).parent / "sentiment_model.pkl.gz"

@st.cache_resource
def load_artifacts():
    with gzip.open(MODEL_PATH, "rb") as file:
        return pickle.load(file)

def preprocess_text(text, stop_words):
    # Same preprocessing used to prepare the downloadable model
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

st.title("🎬 IMDb Movie Review Sentiment Analysis")
st.write("Enter a movie review and the machine-learning model will predict whether it is positive or negative.")

try:
    artifacts = load_artifacts()
except Exception as error:
    st.error("Could not load sentiment_model.pkl. Keep it in the same folder as app.py.")
    st.exception(error)
    st.stop()

review = st.text_area(
    "Enter your movie review",
    placeholder="Example: The movie was amazing. The acting and story were excellent!",
    height=180,
)

model_choice = st.selectbox("Choose a model", ["Logistic Regression", "K-Nearest Neighbors (KNN)"])

if st.button("Predict sentiment", type="primary"):
    if not review.strip():
        st.warning("Please enter a review first.")
    else:
        cleaned_review = preprocess_text(review, artifacts["stop_words"])
        review_vector = artifacts["vectorizer"].transform([cleaned_review])

        model_key = "logistic_regression" if model_choice == "Logistic Regression" else "knn"
        model = artifacts[model_key]
        prediction = model.predict(review_vector)[0]

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(review_vector)[0]
            confidence = float(max(probabilities)) * 100
        else:
            confidence = None

        if prediction.lower() == "positive":
            st.success("Prediction: POSITIVE 😊")
        else:
            st.error("Prediction: NEGATIVE 😞")

        if confidence is not None:
            st.metric("Model confidence", f"{confidence:.2f}%")

st.caption("Model trained on the supplied IMDb Dataset using Bag of Words (CountVectorizer, 5,000 features).")
