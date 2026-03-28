## 🌐 Live Demo

https://imdb-sentiment-dejan.streamlit.app

# 🎬 IMDB Sentiment Analysis (NLP)

This project demonstrates a professional Natural Language Processing (NLP) workflow for sentiment analysis using IMDB movie reviews.

The project includes a trained machine learning model and a Streamlit web application for interactive sentiment prediction.

---

## 🚀 Project Overview

The goal of this project is to classify movie reviews as **positive** or **negative**.

This workflow includes:
- text preprocessing
- stopword removal
- TF-IDF vectorization
- Logistic Regression
- GridSearchCV hyperparameter tuning
- confusion matrix evaluation
- custom prediction examples
- model persistence with joblib
- Streamlit deployment

---

## 🧠 Technologies Used

- Python
- pandas
- scikit-learn
- NLTK
- TF-IDF Vectorizer
- Logistic Regression
- GridSearchCV
- Streamlit
- joblib

---

## 📊 Results

- Test accuracy: approximately **90%**
- Strong performance on unseen text examples

---

## 📁 Project Structure

```text
imdb-sentiment-analysis-nlp/
│
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
├── imdb_sentiment_analysis_nlp.ipynb
└── imdb_sentiment_model.pkl

▶️ Run Locally
Install dependencies:
pip install -r requirements.txt
Run the Streamlit app:
python -m streamlit run app.py

💡 Example Use Cases
movie review sentiment analysis
customer feedback classification
product review analysis
NLP portfolio project

👨‍💻 Author
Dejan Jović
