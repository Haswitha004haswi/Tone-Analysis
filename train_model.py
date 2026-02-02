# train_model.py
# ===============================
# Train Tone Analysis Model using IMDB Dataset
# ===============================

import pandas as pd
import random
import re
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# -------------------------------------------------
# STEP 1: Load IMDB dataset (CSV version)
# -------------------------------------------------
# Make sure imdb_tone_dataset.csv exists in same folder

df = pd.read_csv(r"C:\Users\hashu\Downloads\imdb_tone_dataset.csv")

print("Dataset Loaded Successfully")
print(df.head())
print("\nTone Distribution:")
print(df["tone"].value_counts())

# -------------------------------------------------
# STEP 2: Text Preprocessing
# -------------------------------------------------

def preprocess(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)        # Remove HTML
    text = re.sub(r"[^a-z\s]", " ", text)     # Remove punctuation & numbers
    text = re.sub(r"\s+", " ", text).strip()  # Remove extra spaces
    return text

df["review"] = df["review"].apply(preprocess)

print("\nText preprocessing completed")

# -------------------------------------------------
# STEP 3: Feature Extraction using TF-IDF
# -------------------------------------------------

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X = vectorizer.fit_transform(df["review"])
y = df["tone"]

print("TF-IDF Vectorization completed")

# -------------------------------------------------
# STEP 4: Train-Test Split
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Train-Test split completed")

# -------------------------------------------------
# STEP 5: Train Logistic Regression Model
# -------------------------------------------------

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

print("Model training completed")

# -------------------------------------------------
# STEP 6: Model Evaluation
# -------------------------------------------------

y_pred = model.predict(X_test)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# -------------------------------------------------
# STEP 7: Save Model & Vectorizer
# -------------------------------------------------

pickle.dump(model, open("tone_model.pkl", "wb"))
pickle.dump(vectorizer, open("tfidf_vectorizer.pkl", "wb"))

print("\nModel and Vectorizer saved successfully!")
print("Files created:")
print(" - tone_model.pkl")
print(" - tfidf_vectorizer.pkl")
