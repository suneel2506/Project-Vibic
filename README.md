# 🎵 Music Genre Classifier

A production-grade, end-to-end music genre classification system powered by a **Convolutional Neural Network (CNN)** trained on the **GTZAN dataset**. It classifies audio into **10 music genres** with a polished web interface.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109%2B-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red)

---

## 🎶 Supported Genres

| Genre | Genre | Genre |
|-------|-------|-------|
| 🎸 Blues | 🎻 Classical | 🤠 Country |
| 🪩 Disco | 🎤 Hip-Hop | 🎷 Jazz |
| 🤘 Metal | 🎵 Pop | 🌴 Reggae |
| 🎸 Rock | | |

---

## ✨ Features

- **CNN-based classification** — 4-layer Convolutional Neural Network with BatchNorm & Dropout
- **Mel Spectrogram features** — Audio segmented into 3s chunks, converted to log-Mel spectrograms
- **Automatic dataset download** — GTZAN dataset fetched via `kagglehub`
- **FastAPI REST API** — Upload audio files and get JSON predictions
- **Streamlit Web App** — Beautiful dark-theme UI with audio player, confidence charts, and spectrogram visualization
- **Majority voting** — Predictions averaged across audio segments for robust results
- **Format support** — WAV, MP3, FLAC, OGG, M4A

---

## 📁 Project Structure

```
Music Genre Classifier/
├── data/                      # Raw audio data (GTZAN dataset)
│   └── genres/                # Genre subfolders (blues, classical, etc.)
├── features/                  # Extracted features (NumPy .npz files)
├── models/                    # Saved trained models (.keras)
├── plots/                     # Training plots (accuracy, loss, confusion matrix)
├── backend/                   # FastAPI prediction server
│   ├── __init__.py
│   └── app.py
├── frontend/                  # Streamlit web app
│   ├── __init__.py
│   └── app.py
├── utils/                     # Shared utility modules
│   ├── __init__.py
│   ├── audio_processing.py    # Audio loading, feature extraction
│   ├── dataset.py             # Dataset download & organization
│   ├── model.py               # CNN model definition
│   └── config.py              # Central configuration
├── train.py                   # Main training script
├── predict.py                 # Standalone prediction script
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/suneel2506/Project-Vibic.git
cd Project-Vibic
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the Model

```bash
python train.py
```

This will:
1. Download the GTZAN dataset (~1.2 GB) via kagglehub
2. Extract Mel spectrogram features from all audio files
3. Train the CNN model (up to 100 epochs with early stopping)
4. Save the model to `models/genre_classifier.keras`
5. Generate training plots in `plots/`

**Training Options:**
```bash
python train.py --epochs 50          # Custom epoch count
python train.py --batch-size 64      # Custom batch size
python train.py --no-cache           # Force re-extract features
```

### 5. Run the Web App

**Option A: Streamlit (Recommended)**
```bash
streamlit run frontend/app.py
```
Opens a web interface where you can upload audio and see predictions with visualizations.

**Option B: FastAPI Backend**
```bash
uvicorn backend.app:app --reload --port 8000
```
API docs available at `http://localhost:8000/docs`

---

## 🔮 Predict from Command Line

```bash
python predict.py path/to/song.wav
python predict.py path/to/song.mp3 --top 5
```

Example output:
```
==================================================
  🎶 Predicted Genre: ROCK
  🎯 Confidence:      87.3%
  📊 Segments used:   10
==================================================

  Top 5 Predictions:
    1.         Rock  87.3%  ██████████████████████████
    2.        Metal  5.2%   █
    3.        Blues  3.1%   
    4.      Country  2.0%   
    5.          Pop  1.4%   
```

---

## 📡 API Reference

### `POST /predict`

Upload an audio file to get genre prediction.

**Request:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@song.wav"
```

**Response:**
```json
{
  "genre": "rock",
  "confidence": 0.873,
  "all_predictions": [
    {"genre": "rock", "confidence": 0.873},
    {"genre": "metal", "confidence": 0.052},
    ...
  ],
  "num_segments": 10
}
```

### `GET /health`
Health check — returns model readiness status.

### `GET /genres`
Returns the list of 10 supported genres.

---

## 🧠 Model Architecture

```
Input (128 × 130 × 1) — Mel Spectrogram
    ↓
Conv2D(32) → BatchNorm → ReLU → MaxPool(2×2) → Dropout(0.25)
    ↓
Conv2D(64) → BatchNorm → ReLU → MaxPool(2×2) → Dropout(0.25)
    ↓
Conv2D(128) → BatchNorm → ReLU → MaxPool(2×2) → Dropout(0.25)
    ↓
Conv2D(256) → BatchNorm → ReLU → MaxPool(2×2) → Dropout(0.25)
    ↓
Flatten → Dense(512) → Dense(256) → Dense(10, softmax)
```

**Training Strategy:**
- Optimizer: Adam (lr=0.001)
- Loss: Categorical Cross-Entropy
- Early Stopping (patience=10)
- Learning Rate Reduction on Plateau
- Best model checkpointing

---

## 📊 Dataset

The project uses the **GTZAN Genre Collection**:
- **1,000 audio tracks** (30 seconds each)
- **10 genres**, 100 tracks per genre
- Each track is segmented into **10 × 3-second clips** → **10,000 training samples**

The dataset is downloaded automatically via `kagglehub` on first run.

---

## 🛠️ Requirements

- Python 3.9 – 3.11
- ~2-3 GB disk space (dataset + features + models)
- GPU optional but recommended for faster training

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
