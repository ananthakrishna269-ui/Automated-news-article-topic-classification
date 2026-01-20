import streamlit as st
import pandas as pd
import model_backend

st.set_page_config(page_title="News Topic Classification")

st.title("News Article Topic Classification")

news_text = st.text_area(
    "Enter News Article",
    height=180
)

if st.button("Predict Topic"):
    if news_text.strip() == "":
        st.warning("Please enter some news text.")
    else:
        prediction = model_backend.predict_news_topic(news_text)
        st.success(f"Predicted Topic: **{prediction}**")


