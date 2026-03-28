import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="IMDB Sentiment Analysis",
    page_icon="🎬",
    layout="wide"
)

# -----------------------------
# Session state
# -----------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# -----------------------------
# Custom styling
# -----------------------------
st.markdown("""
    <style>
    .main-title {
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 10px;
    }
    .subtitle {
        font-size: 18px;
        color: #555;
        margin-bottom: 20px;
    }
    .section-title {
        font-size: 28px;
        font-weight: 700;
        margin-top: 20px;
        margin-bottom: 10px;
    }
    .info-box {
        padding: 18px;
        border-radius: 14px;
        background-color: #f7f9fc;
        border: 1px solid #e6eaf0;
        margin-bottom: 15px;
    }
    .confidence-box {
        padding: 24px;
        border-radius: 16px;
        background: linear-gradient(135deg, #f5f7fa, #e4ecf7);
        border: 1px solid #d9e3f0;
        text-align: center;
        box-shadow: 0 4px 14px rgba(0,0,0,0.06);
    }
    .confidence-value {
        font-size: 38px;
        font-weight: 800;
        color: #1f2937;
    }
    .confidence-label {
        font-size: 16px;
        color: #6b7280;
        margin-bottom: 8px;
    }
    .footer {
        text-align: center;
        color: #777;
        font-size: 14px;
        margin-top: 30px;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------
# Load model
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load("imdb_sentiment_model.pkl")

model = load_model()

def predict_sentiment(text: str):
    prediction = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]
    return prediction, probabilities

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.markdown("## About the Project")
    st.write("**Project:** IMDB Sentiment Analysis")
    st.write("**Task:** Binary sentiment classification")
    st.write("**Model:** TF-IDF + Logistic Regression")
    st.write("**Framework:** scikit-learn")
    st.write("**Deployment:** Streamlit")

    st.markdown("## ⚙️ Actions")
    if st.button("Clear History", use_container_width=True):
        st.session_state.history = []
        st.success("History cleared.")

# -----------------------------
# Header
# -----------------------------
st.markdown('<div class="main-title">🎬 IMDB Sentiment Analysis App</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">A deployed NLP application that predicts whether a movie review is positive or negative.</div>',
    unsafe_allow_html=True
)

st.caption("⚙️ Model: TF-IDF + Logistic Regression • Tuned with GridSearchCV")

st.markdown("""
<div class="info-box">
<b>Model components</b>
<ul>
<li>TF-IDF Vectorizer</li>
<li>Logistic Regression</li>
<li>GridSearchCV tuning</li>
</ul>
</div>
""", unsafe_allow_html=True)

# -----------------------------
# Input section
# -----------------------------
st.markdown('<div class="section-title">📝 Enter a Review</div>', unsafe_allow_html=True)

review_text = st.text_area(
    "Enter a movie review:",
    height=220,
    placeholder="Write your review here..."
)

st.caption("Please enter a single movie review for the most accurate prediction.")

if review_text:
    st.info("Input detected. Ready for prediction.")

predict_clicked = st.button("Predict Sentiment", use_container_width=True)

# -----------------------------
# Prediction section
# -----------------------------
if predict_clicked:
    if review_text.strip() == "":
        st.warning("Please enter a review before making a prediction.")
    else:
        with st.spinner("Analyzing text and extracting sentiment patterns..."):
            prediction, probabilities = predict_sentiment(review_text)

        confidence = max(probabilities) * 100

        # Confidence level
        if confidence > 85:
            confidence_level = "High"
        elif confidence > 60:
            confidence_level = "Medium"
        else:
            confidence_level = "Low"

        st.session_state.history.append({
            "text": review_text,
            "prediction": "Positive" if prediction == 1 else "Negative",
            "confidence": f"{confidence:.2f}%",
            "confidence_level": confidence_level
        })

        st.markdown('<div class="section-title">🎯 Prediction Result</div>', unsafe_allow_html=True)

        kpi1, kpi2 = st.columns(2)

        with kpi1:
            if prediction == 1:
                st.success("Positive 😊")
            else:
                st.error("Negative 😡")

        with kpi2:
            st.metric(
                label="Confidence",
                value=f"{confidence:.2f}%",
                delta=confidence_level
            )

        if prediction == 1:
            st.success("The model is confident this review expresses a positive sentiment.")
        else:
            st.error("The model is confident this review expresses a negative sentiment.")

        if confidence > 90:
            st.success("Model confidence status: Very strong")
        elif confidence > 70:
            st.info("Model confidence status: Moderate")
        else:
            st.warning("Model confidence status: Low")

        st.progress(confidence / 100)

        st.caption("⚠️ Note: Predictions are based on statistical patterns and may not always reflect true sentiment.")

        st.markdown('<div class="section-title">📊 Prediction Probabilities</div>', unsafe_allow_html=True)

        proba_df = pd.DataFrame({
            "Sentiment": ["Negative", "Positive"],
            "Probability": [probabilities[0], probabilities[1]]
        })

        st.bar_chart(proba_df.set_index("Sentiment"))

# -----------------------------
# Example section
# -----------------------------
st.markdown("---")
st.markdown('<div class="section-title">💡 Example Reviews</div>', unsafe_allow_html=True)

example_positive = (
    "This movie was absolutely amazing. The acting was fantastic and the story was emotional and engaging."
)

example_negative = (
    "This was one of the worst films I have ever watched. It was boring, slow, and poorly written."
)

col3, col4 = st.columns(2)

with col3:
    with st.expander("Show Positive Example"):
        st.write(example_positive)
        if st.button("Test Positive Example", use_container_width=True):
            pred, prob = predict_sentiment(example_positive)
            conf = max(prob) * 100
            st.success("Prediction: Positive 😊" if pred == 1 else "Prediction: Negative 😡")
            st.metric("Confidence", f"{conf:.2f}%")

with col4:
    with st.expander("Show Negative Example"):
        st.write(example_negative)
        if st.button("Test Negative Example", use_container_width=True):
            pred, prob = predict_sentiment(example_negative)
            conf = max(prob) * 100
            st.success("Prediction: Positive 😊" if pred == 1 else "Prediction: Negative 😡")
            st.metric("Confidence", f"{conf:.2f}%")

# -----------------------------
# History section
# -----------------------------
st.markdown("---")
st.markdown('<div class="section-title">🧠 Prediction History</div>', unsafe_allow_html=True)

if len(st.session_state.history) == 0:
    st.info("No predictions yet.")
else:
    for item in reversed(st.session_state.history):
        st.markdown(f"""
🔹 **Review:** {item['text'][:100]}{'...' if len(item['text']) > 100 else ''}

➡️ **Prediction:** {item['prediction']}

📊 **Confidence:** {item['confidence']}

🏷️ **Confidence Level:** {item['confidence_level']}
---
""")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown(
    '<div class="footer">Built by Dejan Jović • NLP • Machine Learning • Streamlit</div>',
    unsafe_allow_html=True
)
