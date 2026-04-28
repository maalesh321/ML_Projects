# # src/train_model.py
# import pandas as pd
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.linear_model import LogisticRegression
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, classification_report
# import joblib
# import os
# from preprocess import clean_text

# def train_and_save_model(data_path='data/Resume.csv', model_dir='models'):
#     # Load data
#     df = pd.read_csv(data_path)
#     df['cleaned_resume'] = df['resume_text'].apply(clean_text)
    
#     # Vectorize
#     vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
#     X = vectorizer.fit_transform(df['cleaned_resume'])
#     y = df['category']
    
#     # Split
#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
#     # Train
#     model = LogisticRegression(max_iter=1000)
#     model.fit(X_train, y_train)
    
#     # Evaluate
#     y_pred = model.predict(X_test)
#     print("Accuracy:", accuracy_score(y_test, y_pred))
#     print(classification_report(y_test, y_pred))
    
#     # Save
#     os.makedirs(model_dir, exist_ok=True)
#     joblib.dump(vectorizer, os.path.join(model_dir, 'tfidf_vectorizer.pkl'))
#     joblib.dump(model, os.path.join(model_dir, 'logistic_model.pkl'))
#     print("✅ Models saved to", model_dir)

# if __name__ == "__main__":
#     train_and_save_model()


import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
from preprocess import clean_text  # ✅ same folder import

def train_and_save_model(data_path='data/Resume.csv', model_dir='models'):
    # Load CSV
    df = pd.read_csv(data_path)

    # Clean resumes
    df['cleaned_resume'] = df['Resume_str'].apply(clean_text)

    # Vectorize
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    X = vectorizer.fit_transform(df['cleaned_resume'])
    y = df['Category']

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    print("✅ Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, zero_division=1))

    # Save model & vectorizer
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(vectorizer, os.path.join(model_dir, 'tfidf_vectorizer.pkl'))
    joblib.dump(model, os.path.join(model_dir, 'logistic_model.pkl'))
    print("✅ Models saved to", model_dir)

if __name__ == "__main__":
    train_and_save_model()
