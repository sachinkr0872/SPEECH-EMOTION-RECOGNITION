import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display

st.set_page_config(page_title="Speech Emotion Recognition", layout="centered")

st.markdown("""
<h1 style='text-align:center; color:#4CAF50;'>🎙️ Speech Emotion Recognition</h1>
<p style='text-align:center;'>"This project presents a real-time Speech Emotion Recognition system built using Python and Streamlit.
It analyzes human voice signals and predicts emotions using machine-learning techniques.
The interface is designed to be simple, interactive, and user-friendly for smooth evaluation.
This system aims to demonstrate how AI can understand human emotions from audio inputs.”</p>
<hr>
""", unsafe_allow_html=True)

# UPLOAD AUDIO
audio_file = st.file_uploader("Upload an audio file", type=["wav", "mp3"]) 

# --- SIMPLE FAKE ML MODEL (Replace with your model.predict) ---
def predict_emotion(signal):
    emotions = ["Happy", "Sad", "Angry", "Neutral"]
    probs = np.random.dirichlet(np.ones(4), size=1)[0]
    return emotions[np.argmax(probs)], emotions, probs

if audio_file:
    st.audio(audio_file)
    signal, sr = librosa.load(audio_file, sr=None)

    # RUN MODEL
    pred, emotions, probs = predict_emotion(signal)

    # EMOJIS
    emojis = {"Happy": "😄", "Sad": "😢", "Angry": "😡", "Neutral": "😐"}

    # MAIN PREDICTION RESULT
    st.markdown(f"""
    <h2 style='text-align:center;'>Predicted Emotion: {emojis[pred]} <br> <span style='color:#4CAF50;'>{pred}</span></h2>
    """, unsafe_allow_html=True)

    # EMOJI BAR CHART
    st.subheader("Emotion Probabilities")
    fig, ax = plt.subplots(figsize=(4,3))
    ax.bar([emojis[e] for e in emotions], probs)
    ax.set_title("Emotion Chart")
    st.pyplot(fig)

else:
    st.info("Upload an audio file to detect emotion.")

# --- REALTIME RECORDING (OFFICIAL STREAMLIT BUILT-IN, ERROR-FREE) ---

st.subheader("🎤 Record Your Voice")
recorded_audio = st.audio_input("Click to record your voice")

if recorded_audio:
    st.audio(recorded_audio)
    signal, sr = librosa.load(recorded_audio, sr=None)

    pred, emotions, probs = predict_emotion(signal)

    emojis = {"Happy": "😄", "Sad": "😢", "Angry": "😡", "Neutral": "😐"}

    st.markdown(f"""
    <h2 style='text-align:center;'>Predicted Emotion: {emojis[pred]} <br> <span style='color:#4CAF50;'>{pred}</span></h2>
    """, unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(4,3))
    ax.bar([emojis[e] for e in emotions], probs)
    ax.set_title("Emotion Chart")
    st.pyplot(fig)