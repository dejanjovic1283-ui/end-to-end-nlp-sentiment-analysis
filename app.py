import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="IMDB Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("imdb_sentiment_model.pkl")

model = load_model()

def predict_sentiment(text: str):
    prediction = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]
    return prediction, probabilities

st.title("🎬 IMDB Sentiment Analysis App")
st.subheader("Predict whether a movie review is positive or negative")

st.write(
    """
    This application uses a trained NLP machine learning pipeline
    to classify IMDB movie reviews as positive or negative.

    **Model components**
    - TF-IDF Vectorizer
    - Logistic Regression
    - GridSearchCV tuning
    """
)

st.sidebar.header("About the Project")
st.sidebar.write("Project: IMDB Sentiment Analysis")
st.sidebar.write("Task: Binary sentiment classification")
st.sidebar.write("Model: TF-IDF + Logistic Regression")
st.sidebar.write("Framework: scikit-learn")
st.sidebar.write("Deployment: Streamlit")

review_text = st.text_area(
    "Enter a movie review:",
    height=220,
    placeholder="Write your review here..."
)

st.caption("Please enter a single movie review for the most accurate prediction.")

if st.button("Predict Sentiment"):
    if review_text.strip() == "":
        st.warning("Please enter a review before making a prediction.")
    else:
        prediction, probabilities = predict_sentiment(review_text)
        confidence = max(probabilities) * 100

        st.subheader("🎯 Prediction Result")

        if prediction == 1:
            st.success("Positive 😊")
        else:
            st.error("Negative 😡")

        st.metric("Confidence", f"{confidence:.2f}%")

        st.subheader("📊 Prediction Probabilities")

        proba_df = pd.DataFrame({
            "Sentiment": ["Negative", "Positive"],
            "Probability": [probabilities[0], probabilities[1]]
        })

        st.bar_chart(proba_df.set_index("Sentiment"))

st.markdown("---")
st.subheader("Example Reviews")

example_positive = (
    "This movie was absolutely amazing. "
    "The acting was fantastic and the story was emotional and engaging."
)

example_negative = (
    "This was one of the worst films I have ever watched. "
    "It was boring, slow, and poorly written."
)

with st.expander("Show Positive Example"):
    st.write(example_positive)
    if st.button("Test Positive Example"):
        pred, prob = predict_sentiment(example_positive)
        st.success("Prediction: Positive 😊" if pred == 1 else "Prediction: Negative 😡")
        st.metric("Confidence", f"{max(prob) * 100:.2f}%")

with st.expander("Show Negative Example"):
    st.write(example_negative)
    if st.button("Test Negative Example"):
        pred, prob = predict_sentiment(example_negative)
        st.success("Prediction: Positive 😊" if pred == 1 else "Prediction: Negative 😡")
        st.metric("Confidence", f"{max(prob) * 100:.2f}%")

st.markdown("---")
st.caption("Built by Dejan Jović using Streamlit, scikit-learn, and an IMDB sentiment model.")
