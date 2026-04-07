"""
Standalone prediction script.

Usage:
    python predict.py path/to/audio.wav
    python predict.py path/to/audio.mp3 --top 5
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from utils.config import GENRES, MODEL_PATH, setup_logging
from utils.audio_processing import extract_features_for_prediction, normalize_features
from utils.model import load_trained_model

logger = logging.getLogger(__name__)


def predict_genre(filepath: str, model=None, top_k: int = 3):
    """
    Predict the genre of an audio file.

    Uses majority voting across segments for robust prediction.

    Args:
        filepath: path to audio file
        model: pre-loaded Keras model (loaded if None)
        top_k: number of top predictions to return

    Returns:
        dict with keys: genre, confidence, all_predictions
    """
    if model is None:
        model = load_trained_model()

    # Load normalization stats
    norm_path = str(MODEL_PATH).replace(".keras", "_norm_stats.npz")
    norm_file = Path(norm_path)
    
    # Extract features
    X = extract_features_for_prediction(filepath)

    # Normalize if stats exist
    if norm_file.exists():
        stats = np.load(norm_path)
        mean, std = stats["mean"], stats["std"]
        std[std == 0] = 1
        X = (X - mean) / std

    # Predict on all segments
    predictions = model.predict(X, verbose=0)

    # Average predictions across all segments (soft voting)
    avg_prediction = np.mean(predictions, axis=0)

    # Get results
    predicted_idx = np.argmax(avg_prediction)
    predicted_genre = GENRES[predicted_idx]
    confidence = float(avg_prediction[predicted_idx])

    # All genre predictions sorted by confidence
    sorted_indices = np.argsort(avg_prediction)[::-1]
    all_predictions = [
        {
            "genre": GENRES[i],
            "confidence": float(avg_prediction[i]),
        }
        for i in sorted_indices
    ]

    return {
        "genre": predicted_genre,
        "confidence": confidence,
        "all_predictions": all_predictions[:top_k],
        "full_predictions": all_predictions,
        "num_segments": len(predictions),
    }


def main():
    parser = argparse.ArgumentParser(description="Predict the genre of an audio file.")
    parser.add_argument("audio_file", type=str, help="Path to the audio file")
    parser.add_argument("--top", type=int, default=5, help="Number of top predictions to show")
    parser.add_argument("--model", type=str, default=None, help="Path to model file")
    args = parser.parse_args()

    setup_logging()

    filepath = Path(args.audio_file)
    if not filepath.exists():
        logger.error(f"File not found: {filepath}")
        sys.exit(1)

    logger.info(f"🎵 Analyzing: {filepath.name}")

    model = load_trained_model(args.model) if args.model else None
    result = predict_genre(str(filepath), model=model, top_k=args.top)

    print("\n" + "=" * 50)
    print(f"  🎶 Predicted Genre: {result['genre'].upper()}")
    print(f"  🎯 Confidence:      {result['confidence'] * 100:.1f}%")
    print(f"  📊 Segments used:   {result['num_segments']}")
    print("=" * 50)

    print(f"\n  Top {args.top} Predictions:")
    for i, pred in enumerate(result["all_predictions"], 1):
        bar = "█" * int(pred["confidence"] * 30)
        print(f"    {i}. {pred['genre']:>12s}  {pred['confidence'] * 100:5.1f}%  {bar}")

    print()


if __name__ == "__main__":
    main()
