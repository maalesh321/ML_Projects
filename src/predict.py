# # src/predict.py
# import joblib
# import os
# from preprocess import clean_text

# def load_model():
#     vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
#     model = joblib.load('models/logistic_model.pkl')
#     return vectorizer, model

# def predict_category(resume_text: str) -> str:
#     vectorizer, model = load_model()
#     cleaned = clean_text(resume_text)
#     vector = vectorizer.transform([cleaned])
#     prediction = model.predict(vector)[0]
#     return prediction


import joblib
from src.preprocess import clean_text

# Load model and vectorizer
MODEL_PATH = "models/logistic_model.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

def predict_category(text):
    """
    Predicts the job category from resume text.
    """
    cleaned_text = clean_text(text)
    vectorized_text = vectorizer.transform([cleaned_text])
    prediction = model.predict(vectorized_text)[0]
    return prediction
