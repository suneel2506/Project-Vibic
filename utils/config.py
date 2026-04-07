"""
Central configuration for the Music Genre Classification system.
All paths, hyperparameters, and constants are defined here.
"""

import os
import logging
from pathlib import Path

# ──────────────────────────────────────────────
# Project Root
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ──────────────────────────────────────────────
# Directory Paths
# ──────────────────────────────────────────────
DATA_DIR = PROJECT_ROOT / "data"
GENRES_DIR = DATA_DIR / "genres"
FEATURES_DIR = PROJECT_ROOT / "features"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "plots"

# Ensure directories exist
for d in [DATA_DIR, GENRES_DIR, FEATURES_DIR, MODELS_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Audio Parameters
# ──────────────────────────────────────────────
SAMPLE_RATE = 22050          # Hz — standard for music analysis
DURATION = 3                 # seconds per segment
N_MELS = 128                 # Mel frequency bins
N_MFCC = 13                  # MFCC coefficients
HOP_LENGTH = 512             # Hop length for STFT
N_FFT = 2048                 # FFT window size
TRACK_DURATION = 30          # Full track duration in GTZAN

# Derived constants
SAMPLES_PER_SEGMENT = SAMPLE_RATE * DURATION
NUM_SEGMENTS_PER_TRACK = TRACK_DURATION // DURATION

# ──────────────────────────────────────────────
# Genre Labels
# ──────────────────────────────────────────────
GENRES = [
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock",
]
NUM_GENRES = len(GENRES)

# ──────────────────────────────────────────────
# Training Hyperparameters
# ──────────────────────────────────────────────
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1

# ──────────────────────────────────────────────
# Model Paths
# ──────────────────────────────────────────────
MODEL_FILENAME = "genre_classifier.keras"
MODEL_PATH = MODELS_DIR / MODEL_FILENAME

# ──────────────────────────────────────────────
# Feature File Paths
# ──────────────────────────────────────────────
FEATURES_FILE = FEATURES_DIR / "features.npz"

# ──────────────────────────────────────────────
# Backend Configuration
# ──────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
MAX_UPLOAD_SIZE_MB = 50

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level=logging.INFO):
    """Configure project-wide logging."""
    logging.basicConfig(
        level=level,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
    )
    # Suppress noisy libraries
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("h5py").setLevel(logging.WARNING)


# Auto-setup logging on import
setup_logging()
