import streamlit as st
from src.predict import predict_review

st.title("🎬 Movie Review Bias Detector")

review = st.text_area("Enter review")
rating = st.slider("Rating (1-10)", 1, 10)

if st.button("Analyze"):
    result = predict_review(review, rating)
    st.success(f"Result: {result}")