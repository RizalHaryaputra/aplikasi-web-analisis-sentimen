import streamlit as st
from textblob import TextBlob
import pandas as pd
import altair as alt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from deep_translator import GoogleTranslator


# --- Helper: Convert TextBlob sentiment to DataFrame ---
def convert_to_df(sentiment):
    sentiment_dict = {
        'Polarity': sentiment.polarity,
        'Subjectivity': sentiment.subjectivity
    }
    sentiment_df = pd.DataFrame(sentiment_dict.items(), columns=['Metric', 'Value'])
    return sentiment_df


# --- Helper: Cached translation for repeated words ---
@st.cache_data(show_spinner=False)
def translate_cached(words, source='en', target='id'):
    translator = GoogleTranslator(source=source, target=target)
    cache = {}
    translated = []
    for w in words:
        if w not in cache:
            try:
                cache[w] = translator.translate(w)
            except Exception:
                cache[w] = w  # fallback jika gagal
        translated.append(cache[w])
    return translated


# --- Function: Token-level analysis with back translation ---
def analyze_token_sentiment_with_translation(text):
    analyzer = SentimentIntensityAnalyzer()
    translator_en = GoogleTranslator(source='auto', target='en')

    try:
        english_text = translator_en.translate(text)
    except Exception:
        english_text = text  # fallback jika translasi gagal

    tokens = english_text.split()
    unique_tokens = list(set(tokens))

    data = []
    for token in unique_tokens:
        score = analyzer.polarity_scores(token)['compound']
        if score > 0.1:
            category = 'Positif'
        elif score < -0.1:
            category = 'Negatif'
        else:
            category = 'Netral'
        data.append({'token_en': token, 'Skor': score, 'Kategori': category})

    indo_tokens = translate_cached([d['token_en'] for d in data], source='en', target='id')
    for i, indo_token in enumerate(indo_tokens):
        data[i]['Kata (Indo)'] = indo_token

    df = pd.DataFrame(data)[['Kata (Indo)', 'Skor', 'Kategori']]
    df = df.sort_values(by='Skor', ascending=False).reset_index(drop=True)
    return df


# --- Function: Main Streamlit app ---
def main():
    st.set_page_config(page_title="Analisis Sentimen Bahasa Indonesia", page_icon="🇮🇩", layout="wide")
    st.title("📊 Analisis Sentimen Bahasa Indonesia")
    st.caption("Analisis otomatis menggunakan kombinasi TextBlob, VADER, dan GoogleTranslator")

    menu = ["Beranda", "Tentang"]
    choice = st.sidebar.selectbox("Menu", menu)

    if choice == "Beranda":
        with st.form("nlpForm"):
            raw_text = st.text_area("📝 Masukkan teks Bahasa Indonesia di sini:")
            submit_button = st.form_submit_button(label='Analisis')

        if submit_button and raw_text.strip():
            st.info("🔍 Hasil Analisis")

            col1, col2 = st.columns(2)

            with col1:
                translator_en = GoogleTranslator(source='auto', target='en')
                translated_text = translator_en.translate(raw_text)

                st.markdown("### 🗣️ Teks Asli")
                st.write(raw_text)
                st.markdown("### 🌐 Terjemahan ke Bahasa Inggris")
                st.write(translated_text)

                sentiment = TextBlob(translated_text).sentiment
                st.markdown("### 📈 Hasil Analisis TextBlob")
                st.write(sentiment)

                if sentiment.polarity > 0:
                    st.success("Sentimen: **Positif 😄**")
                elif sentiment.polarity < 0:
                    st.error("Sentimen: **Negatif 😠**")
                else:
                    st.info("Sentimen: **Netral 😐**")

                result_df = convert_to_df(sentiment)
                st.dataframe(result_df, use_container_width=True)

                c = alt.Chart(result_df).mark_bar(size=60).encode(
                    x=alt.X('Metric', sort=None),
                    y='Value',
                    color='Metric',
                    tooltip=['Metric', 'Value']
                ).properties(title='Visualisasi Sentimen (TextBlob)')
                st.altair_chart(c, use_container_width=True)

            with col2:
                st.markdown("### 🧩 Analisis Token (VADER + Terjemahan Balik)")
                token_df = analyze_token_sentiment_with_translation(raw_text)
                st.dataframe(token_df, use_container_width=True)

    else:
        st.subheader("Tentang Aplikasi")
        st.markdown("""
        Aplikasi ini menganalisis **sentimen teks Bahasa Indonesia** menggunakan kombinasi pendekatan berikut:
        1. **GoogleTranslator** → menerjemahkan teks ke Bahasa Inggris.
        2. **TextBlob** → menghitung *polarity* & *subjectivity* dari teks terjemahan.
        3. **VADER** → menganalisis sentimen per token (kata) dalam teks.
        4. Token dikembalikan ke Bahasa Indonesia agar hasil mudah dipahami.
        
        🔧 Dibuat dengan Streamlit, Altair, dan NLP tools sederhana.
        """)


if __name__ == '__main__':
    main()
