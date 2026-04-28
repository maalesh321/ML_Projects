
# # src/preprocess.py
# import re
# import nltk
# from nltk.corpus import stopwords
# from nltk.stem import PorterStemmer

# nltk.download('stopwords', quiet=True)
# nltk.download('punkt', quiet=True)

# stop_words = set(stopwords.words('english'))
# stemmer = PorterStemmer()

# def clean_text(text):
#     if not isinstance(text, str):
#         return ""
#     # Lowercase
#     text = text.lower()
#     # Remove URLs, emails, special chars
#     text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
#     text = re.sub(r'\S+@\S+', '', text)
#     text = re.sub(r'[^a-zA-Z\s]', '', text)
#     # Tokenize and remove stopwords
#     words = text.split()
#     words = [stemmer.stem(word) for word in words if word not in stop_words]
#     return ' '.join(words)



import re
import string

def clean_text(text):
    """
    Cleans resume text for ML prediction.
    - Lowercases
    - Removes URLs, numbers, punctuation, and extra spaces
    """
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text
