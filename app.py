import streamlit as st
import pickle
import re

# Load saved model and vectorizer
model = pickle.load(open("tone_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

# Preprocessing function
def preprocess(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Streamlit UI
st.set_page_config(page_title="Tone Analysis App")

st.title("🎭 Tone Analysis using IMDB Reviews")
st.write("Enter a movie review and predict its emotional tone")

user_input = st.text_area("Enter your review here:")

if st.button("Predict Tone"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        clean_text = preprocess(user_input)
        vector = vectorizer.transform([clean_text])
        prediction = model.predict(vector)[0]

        st.success(f"Predicted Tone: **{prediction.upper()}**")
