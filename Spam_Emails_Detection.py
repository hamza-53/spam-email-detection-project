import os
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="Spam Detection App", layout="centered")

st.title("📧 Spam Email Detection")
st.write("Enter an email message and check whether it's Spam or Not")

# -------------------------------
# Load Dataset (Better way)
# -------------------------------
@st.cache_data
def load_data():
    file_path = os.path.join(os.getcwd(), "spam_or_not_spam.csv")
    data = pd.read_csv(file_path)
    return data

data = load_data()

# -------------------------------
# Data Cleaning
# -------------------------------
data.drop_duplicates(inplace=True)
data['email'] = data['email'].fillna("")

# -------------------------------
# Features & Labels
# -------------------------------
X = data['email']
y = data['label']

# -------------------------------
# Train Model
# -------------------------------
@st.cache_resource
def train_model(X, y):
    vectorizer = CountVectorizer()
    X_vectorized = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vectorized, y, test_size=0.2, random_state=42
    )

    model = MultinomialNB()
    model.fit(X_train, y_train)

    return model, vectorizer

model, vectorizer = train_model(X, y)

# -------------------------------
# User Input
# -------------------------------
user_input = st.text_area("✉️ Enter Email Text")

# -------------------------------
# Prediction
# -------------------------------
if st.button("Check Spam"):
    if user_input.strip() == "":
        st.warning("Please enter some text!")
    else:
        input_vector = vectorizer.transform([user_input])
        prediction = model.predict(input_vector)[0]

        if prediction == 1:
            st.error("🚨 This is SPAM")
        else:
            st.success("✅ This is NOT Spam")

# -------------------------------
# Show Data (Optional)
# -------------------------------
if st.checkbox("Show Dataset"):
    st.dataframe(data.head())