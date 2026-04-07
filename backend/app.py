"""
FastAPI backend for the Music Genre Classifier.

Endpoints:
    POST /predict    — Upload audio file, get genre prediction
    GET  /health     — Health check
    GET  /genres     — List supported genres

Usage:
    uvicorn backend.app:app --reload --port 8000
"""

import os
import sys
import tempfile
import logging
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.config import GENRES, MODEL_PATH, MAX_UPLOAD_SIZE_MB
from utils.model import load_trained_model
from utils.dataset import convert_to_wav

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# App Initialization
# ──────────────────────────────────────────────

app = FastAPI(
    title="Music Genre Classifier API",
    description="Upload an audio file and get its predicted music genre.",
    version="1.0.0",
)

# CORS — allow frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model (loaded once at startup)
_model = None


def get_model():
    """Lazy-load the trained model."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Model not found at {MODEL_PATH}. Please train the model first using `python train.py`.",
            )
        _model = load_trained_model()
    return _model


# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    model_ready = MODEL_PATH.exists()
    return {
        "status": "healthy",
        "model_ready": model_ready,
        "model_path": str(MODEL_PATH),
    }


@app.get("/genres")
async def list_genres():
    """Return the list of supported genres."""
    return {"genres": GENRES, "count": len(GENRES)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Upload an audio file and receive genre prediction.

    Supported formats: wav, mp3, flac, ogg, m4a
    Max file size: 50 MB

    Returns:
        genre: predicted genre name
        confidence: prediction confidence (0-1)
        all_predictions: sorted list of {genre, confidence} for all genres
    """
    # Validate file extension
    allowed_extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".wma", ".au"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format: {suffix}. Supported: {', '.join(allowed_extensions)}",
        )

    # Read file content
    content = await file.read()

    # Check file size
    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_SIZE_MB:
        raise HTTPException(
            status_code=400,
            detail=f"File too large: {size_mb:.1f} MB. Max: {MAX_UPLOAD_SIZE_MB} MB.",
        )

    # Process in temp directory
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            # Save uploaded file
            input_path = os.path.join(tmp_dir, f"upload{suffix}")
            with open(input_path, "wb") as f:
                f.write(content)

            # Convert to WAV if needed
            wav_path = os.path.join(tmp_dir, "audio.wav")
            if suffix != ".wav":
                convert_to_wav(input_path, wav_path)
            else:
                wav_path = input_path

            # Load model and predict
            model = get_model()

            from predict import predict_genre
            result = predict_genre(wav_path, model=model, top_k=10)

            return JSONResponse(content={
                "genre": result["genre"],
                "confidence": result["confidence"],
                "all_predictions": result["full_predictions"],
                "num_segments": result["num_segments"],
            })

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.on_event("startup")
async def startup_event():
    """Pre-load model on startup if available."""
    if MODEL_PATH.exists():
        try:
            get_model()
            logger.info("✅ Model loaded successfully on startup.")
        except Exception as e:
            logger.warning(f"Could not pre-load model: {e}")
    else:
        logger.warning(
            f"⚠️  No trained model found at {MODEL_PATH}. "
            "Run `python train.py` first."
        )
