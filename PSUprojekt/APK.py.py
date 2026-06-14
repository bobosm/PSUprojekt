from tabnanny import verbose
import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="Analiza sentimenata teksta", page_icon="🐦", layout="wide")

@st.cache_resource
def ucitaj_model():
    keras_model = load_model('sentiment_model.keras')
    with open('tokenizer.pickle', 'rb') as f:
        tokenizer = pickle.load(f)
    with open('vectorizer.pickle', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('log_reg.pickle', 'rb') as f:
        log_reg = pickle.load(f)
    with open('knn.pickle', 'rb') as f:
        knn = pickle.load(f)
    return keras_model, tokenizer, vectorizer, log_reg, knn

keras_model, tokenizer, vectorizer, log_reg, knn = ucitaj_model()

max_duljina = 280
oznake = {0: 'Negativan 🥺', 1: 'Neutralan 😐', 2: 'Pozitivan 😀'}

st.title("Analiza Sentimenata teksta")
st.write("Upišite nekakav tekst i provjerite kako ga doživljavaju različiti AI modeli (trenirani na TweetEval datasetu).")

odabrani_model = st.selectbox(
    "Odaberite model za analizu:",
    ("Neuronska mreža (Keras + Embeddings)", "Logistička regresija", "KNN (K najbližih susjeda)")
    )

unos_teksta = st.text_area("Upišite tekst ovdje (na engleskom):", placeholder="Npr. I absolutely love this! ili... I Hate this!")

if st.button("Analiziraj sentiment", type="primary"):
    if unos_teksta.strip() == "":
        st.warning("Molim Vas, upišite neki tekst prije analize!")
    else:
        with st.spinner("Model razmišlja..."):
            if odabrani_model == "Neuronska mreža (Keras + Embeddings)":
                sekvenca = tokenizer.texts_to_sequences([unos_teksta])
                obradeni_tekst = pad_sequences(sekvenca, maxlen=max_duljina)
                vjerojatnosti = keras_model.predict(obradeni_tekst, verbose=0)[0]
            else:
                obradeni_tekst = vectorizer.transform([unos_teksta])
                if odabrani_model == "Logistička regresija":
                    vjerojatnosti = log_reg.predict_proba(obradeni_tekst)[0]
                elif odabrani_model == "KNN (K najbližih susjeda)":
                    vjerojatnosti = knn.predict_proba(obradeni_tekst)[0]

            pobjednicka_klasa = np.argmax(vjerojatnosti)
            sigurnost = vjerojatnosti[pobjednicka_klasa]

            st.divider()
            st.subheader(f"Rezultat: {oznake[pobjednicka_klasa]}")
            st.write(f"Sigurnost modela: {sigurnost * 100:.2f}%")

            st.progress(float(sigurnost))

            st.write("----")
            st.write("Detaljan pregled koliko je model siguran u koju opciju:")
            kol1, kol2, kol3 = st.columns(3)
            kol1.metric("Negativan", f"{vjerojatnosti[0] * 100:.1f}%")
            kol2.metric("Neutralan", f"{vjerojatnosti[1] * 100:.1f}%")
            kol3.metric("Pozitivan", f"{vjerojatnosti[2] * 100:.1f}%")