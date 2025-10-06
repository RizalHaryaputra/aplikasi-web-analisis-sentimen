import streamlit as st
import pandas as pd
import altair as alt
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Load model publik untuk Bahasa Indonesia
@st.cache_resource
def load_model():
    model_name = "indolem/indobert-base-uncased-sentiment"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    return tokenizer, model

tokenizer, model = load_model()

# Fungsi analisis sentimen Bahasa Indonesia
def predict_sentiment(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    labels = ['negative', 'neutral', 'positive']
    predicted_label = labels[torch.argmax(probs)]
    confidence = torch.max(probs).item()
    return predicted_label, confidence, dict(zip(labels, probs[0].tolist()))

# Konversi hasil ke dataframe
def convert_to_df(prob_dict):
    return pd.DataFrame(prob_dict.items(), columns=['sentiment', 'probability'])

# Streamlit App
def main():
    st.title("Analisis Sentimen Bahasa Indonesia 🇮🇩")
    st.subheader("Menggunakan Model IndoBERT (IndoLEM)")

    menu = ["Home", "About"]
    choice = st.sidebar.selectbox("Menu", menu)

    if choice == "Home":
        st.subheader("Masukkan Teks")

        with st.form("nlpForm"):
            raw_text = st.text_area("Masukkan kalimat Bahasa Indonesia:")
            submit_button = st.form_submit_button(label='Analisis')

        col1, col2 = st.columns(2)

        if submit_button:
            with col1:
                st.info("Hasil Analisis")
                label, conf, prob_dict = predict_sentiment(raw_text)
                st.write(f"Sentimen: **{label.upper()}** ({conf:.2f})")

                if label == "positive":
                    st.markdown("Hasil: **Positif 😄**")
                elif label == "negative":
                    st.markdown("Hasil: **Negatif 😠**")
                else:
                    st.markdown("Hasil: **Netral 😐**")

                result_df = convert_to_df(prob_dict)
                chart = alt.Chart(result_df).mark_bar().encode(
                    x='sentiment',
                    y='probability',
                    color='sentiment'
                )
                st.altair_chart(chart, use_container_width=True)

            with col2:
                st.info("Detail Probabilitas")
                st.dataframe(result_df)

    else:
        st.subheader("Tentang")
        st.write("""
        Aplikasi ini menggunakan model IndoBERT (`indolem/indobert-base-uncased-sentiment`)
        dari Hugging Face untuk mendeteksi sentimen teks Bahasa Indonesia.
        """)

if __name__ == '__main__':
    main()
