import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import requests
# FAQ laden
df = pd.read_csv("faq.csv")
# TF-IDF Vektorisierer erstellen & FAQ Fragen vektorisieren
vectorizer = TfidfVectorizer().fit(df["frage"])
faq_vectors = vectorizer.transform(df["frage"])
def ollama_chat(prompt, model="llama2"):
    url = "http://localhost:11434/api/generate"
    response = requests.post(url, json={"model": model, "prompt": prompt})
    if response.status_code == 200:
        return response.json()["response"]
    else:
        return "Fehler bei der Kommunikation mit Ollama."
st.title("Hi, ich bin dein Fahrschul-Chatbot!")
user_input = st.text_input("Stell mir eine Frage:")
if user_input:
    user_vec = vectorizer.transform([user_input])
    similarities = cosine_similarity(user_vec, faq_vectors).flatten()
    # Index der besten Übereinstimmung
    best_idx = np.argmax(similarities)
    best_score = similarities[best_idx]
    # Schwelle: nur FAQ benutzen, wenn Ähnlichkeit > 0.3 (kann angepasst werden)
    if best_score > 0.5:
        answer = df.iloc[best_idx]["antwort"]
        st.markdown(f"**Antwort aus FAQ:** {answer}")
    else:
        st.markdown("Keine passende FAQ gefunden – frage die KI …")
        ai_answer = ollama_chat(user_input)
        st.markdown(f"**KI-Antwort:** {ai_answer}")