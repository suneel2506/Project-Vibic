"""
Streamlit frontend for the Music Genre Classifier.

Features:
    - Drag-and-drop audio upload
    - Built-in audio player
    - Real-time genre prediction with confidence chart
    - Mel spectrogram visualization
    - Premium dark theme

Usage:
    streamlit run frontend/app.py
"""

import sys
import tempfile
from pathlib import Path

import streamlit as st
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
import librosa.display

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.config import GENRES, MODEL_PATH, SAMPLE_RATE, N_MELS, HOP_LENGTH, N_FFT
from utils.model import load_trained_model
from utils.dataset import convert_to_wav

# ──────────────────────────────────────────────
# Page Config & Custom CSS
# ──────────────────────────────────────────────

st.set_page_config(
    page_title="Music Genre Classifier",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    * { font-family: 'Inter', sans-serif; }

    .main { background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%); }
    
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%);
    }

    /* Header */
    .hero-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0;
        letter-spacing: -0.02em;
    }

    .hero-subtitle {
        font-size: 1.1rem;
        color: #a0a0c0;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 300;
    }

    /* Genre result card */
    .genre-card {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.15), rgba(118, 75, 162, 0.15));
        border: 1px solid rgba(102, 126, 234, 0.3);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        backdrop-filter: blur(10px);
        margin: 1rem 0;
    }

    .genre-name {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .confidence-score {
        font-size: 1.3rem;
        color: #a0a0c0;
        margin-top: 0.5rem;
    }

    /* Sidebar */
    .css-1d391kg { background: #12122a; }
    
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #12122a, #1a1a3e);
    }

    /* Upload area */
    .stFileUploader > div {
        border: 2px dashed rgba(102, 126, 234, 0.4) !important;
        border-radius: 16px !important;
        background: rgba(102, 126, 234, 0.05) !important;
    }

    /* Info boxes */
    .info-box {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1rem 1.5rem;
        margin: 0.5rem 0;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🎵 About")
    st.markdown(
        """
        This app uses a **Convolutional Neural Network** trained on the 
        **GTZAN dataset** to classify music into **10 genres**.
        
        Upload any audio file and the AI will predict its genre 
        with confidence scores.
        """
    )

    st.markdown("---")
    st.markdown("### 🎶 Supported Genres")
    genre_emojis = {
        "blues": "🎸", "classical": "🎻", "country": "🤠",
        "disco": "🪩", "hiphop": "🎤", "jazz": "🎷",
        "metal": "🤘", "pop": "🎵", "reggae": "🌴", "rock": "🎸",
    }
    for genre in GENRES:
        emoji = genre_emojis.get(genre, "🎵")
        st.markdown(f"  {emoji} {genre.capitalize()}")

    st.markdown("---")
    st.markdown("### 📁 Supported Formats")
    st.markdown("WAV, MP3, FLAC, OGG, M4A")

    st.markdown("---")
    st.markdown("### ⚙️ Model Info")
    model_exists = MODEL_PATH.exists()
    if model_exists:
        st.success("✅ Model loaded")
    else:
        st.error("❌ No model found — run `python train.py` first")


# ──────────────────────────────────────────────
# Main Content
# ──────────────────────────────────────────────

st.markdown('<h1 class="hero-title">🎵 Music Genre Classifier</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-subtitle">Upload an audio file and let AI predict its genre</p>',
    unsafe_allow_html=True,
)

# Upload
uploaded_file = st.file_uploader(
    "Drop your audio file here",
    type=["wav", "mp3", "flac", "ogg", "m4a"],
    help="Upload a music track to classify its genre",
)

if uploaded_file is not None:
    # Audio player
    st.markdown("### 🔊 Preview")
    st.audio(uploaded_file, format=f"audio/{Path(uploaded_file.name).suffix[1:]}")

    # Predict
    if not MODEL_PATH.exists():
        st.error(
            "⚠️ No trained model found! Please run `python train.py` first "
            "to train the genre classifier."
        )
    else:
        with st.spinner("🔍 Analyzing audio..."):
            try:
                # Save to temp file
                with tempfile.NamedTemporaryFile(
                    suffix=Path(uploaded_file.name).suffix,
                    delete=False,
                ) as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                # Convert to wav if needed
                suffix = Path(uploaded_file.name).suffix.lower()
                if suffix != ".wav":
                    wav_tmp = tmp_path.replace(suffix, ".wav")
                    convert_to_wav(tmp_path, wav_tmp)
                    audio_path = wav_tmp
                else:
                    audio_path = tmp_path

                # Load model and predict
                from predict import predict_genre

                @st.cache_resource
                def load_model():
                    return load_trained_model()

                model = load_model()
                result = predict_genre(audio_path, model=model, top_k=10)

                # ── Results Display ────────────────
                st.markdown("---")

                col1, col2 = st.columns([1, 1])

                with col1:
                    # Genre Card
                    emoji = genre_emojis.get(result["genre"], "🎵")
                    st.markdown(
                        f"""
                        <div class="genre-card">
                            <div style="font-size: 4rem;">{emoji}</div>
                            <div class="genre-name">{result['genre']}</div>
                            <div class="confidence-score">
                                {result['confidence'] * 100:.1f}% confidence
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Stats
                    c1, c2 = st.columns(2)
                    c1.metric("Segments Analyzed", result["num_segments"])
                    c2.metric("Top Confidence", f"{result['confidence'] * 100:.1f}%")

                with col2:
                    # Confidence bar chart
                    st.markdown("### 📊 Genre Confidence Scores")

                    chart_data = result["full_predictions"]
                    genre_names = [d["genre"].capitalize() for d in chart_data]
                    confidences = [d["confidence"] * 100 for d in chart_data]

                    fig, ax = plt.subplots(figsize=(8, 5))
                    fig.patch.set_facecolor("#0f0c29")
                    ax.set_facecolor("#0f0c29")

                    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(genre_names)))
                    bars = ax.barh(genre_names[::-1], confidences[::-1], color=colors[::-1], height=0.6)

                    ax.set_xlabel("Confidence (%)", color="white", fontsize=11)
                    ax.tick_params(colors="white", labelsize=10)
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    ax.spines["bottom"].set_color("#333")
                    ax.spines["left"].set_color("#333")
                    ax.set_xlim(0, 100)

                    for bar, conf in zip(bars, confidences[::-1]):
                        if conf > 5:
                            ax.text(
                                bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                                f"{conf:.1f}%", va="center", color="white", fontsize=9,
                            )

                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()

                # ── Spectrogram ────────────────────
                st.markdown("---")
                st.markdown("### 🎼 Mel Spectrogram Visualization")

                audio_signal, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=30)
                mel_spec = librosa.feature.melspectrogram(
                    y=audio_signal, sr=sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
                )
                mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

                fig2, ax2 = plt.subplots(figsize=(14, 4))
                fig2.patch.set_facecolor("#0f0c29")
                ax2.set_facecolor("#0f0c29")

                img = librosa.display.specshow(
                    mel_spec_db, sr=sr, hop_length=HOP_LENGTH,
                    x_axis="time", y_axis="mel", ax=ax2, cmap="magma",
                )
                cbar = fig2.colorbar(img, ax=ax2, format="%+2.0f dB")
                cbar.ax.yaxis.set_tick_params(color="white")
                plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
                cbar.set_label("dB", color="white")

                ax2.set_title("Mel Spectrogram", color="white", fontsize=13, fontweight="bold")
                ax2.set_xlabel("Time (s)", color="white")
                ax2.set_ylabel("Mel Frequency", color="white")
                ax2.tick_params(colors="white")

                plt.tight_layout()
                st.pyplot(fig2)
                plt.close()

                # Cleanup
                import os
                try:
                    os.unlink(tmp_path)
                    if suffix != ".wav":
                        os.unlink(audio_path)
                except:
                    pass

            except Exception as e:
                st.error(f"❌ Error during prediction: {str(e)}")
                st.info("Make sure you have a trained model. Run `python train.py` first.")

else:
    # Empty state
    st.markdown(
        """
        <div class="info-box" style="text-align: center; padding: 3rem;">
            <div style="font-size: 4rem; margin-bottom: 1rem;">🎶</div>
            <div style="font-size: 1.2rem; color: #a0a0c0; font-weight: 300;">
                Upload a music file to get started
            </div>
            <div style="font-size: 0.9rem; color: #606080; margin-top: 0.5rem;">
                Supports WAV, MP3, FLAC, OGG, and M4A formats
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
