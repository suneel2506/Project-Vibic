"""
Audio loading, pre-processing, and feature extraction.
Handles Mel Spectrograms, MFCCs, and Chroma features.
"""

import logging

import numpy as np
import librosa
from tqdm import tqdm

from utils.config import (
    SAMPLE_RATE,
    DURATION,
    N_MELS,
    N_MFCC,
    HOP_LENGTH,
    N_FFT,
    SAMPLES_PER_SEGMENT,
    NUM_SEGMENTS_PER_TRACK,
    FEATURES_FILE,
    GENRES,
    NUM_GENRES,
)

logger = logging.getLogger(__name__)


def load_audio(filepath: str, sr: int = SAMPLE_RATE, duration: float = None, offset: float = 0.0):
    """
    Load an audio file using librosa.
    Returns (audio_signal, sample_rate).
    """
    try:
        audio, sr_out = librosa.load(filepath, sr=sr, duration=duration, offset=offset)
        return audio, sr_out
    except Exception as e:
        logger.error(f"Failed to load audio: {filepath} — {e}")
        return None, sr


def pad_or_trim(audio: np.ndarray, target_length: int) -> np.ndarray:
    """Ensure audio signal has exactly target_length samples."""
    if len(audio) > target_length:
        return audio[:target_length]
    elif len(audio) < target_length:
        return np.pad(audio, (0, target_length - len(audio)), mode="constant")
    return audio


def extract_mel_spectrogram(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Extract a log-scaled Mel spectrogram.
    Returns shape: (n_mels, time_steps)
    """
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db


def extract_mfcc(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Extract MFCC features.
    Returns shape: (n_mfcc, time_steps)
    """
    mfcc = librosa.feature.mfcc(
        y=audio, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    return mfcc


def extract_chroma(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Extract Chroma (pitch class) features.
    Returns shape: (12, time_steps)
    """
    chroma = librosa.feature.chroma_stft(
        y=audio, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    return chroma


def segment_audio(audio: np.ndarray, sr: int = SAMPLE_RATE, segment_duration: int = DURATION):
    """
    Split audio into fixed-length segments.
    Yields (segment_audio, segment_index).
    """
    samples_per_seg = sr * segment_duration
    num_segments = len(audio) // samples_per_seg

    for s in range(num_segments):
        start = s * samples_per_seg
        end = start + samples_per_seg
        segment = audio[start:end]
        yield segment, s


def extract_features_from_audio(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Extract Mel spectrogram from a single audio segment.
    Returns shape: (n_mels, time_steps, 1) — ready for CNN input.
    """
    audio = pad_or_trim(audio, SAMPLES_PER_SEGMENT)
    mel = extract_mel_spectrogram(audio, sr)
    # Add channel dimension
    return mel[..., np.newaxis]


def build_feature_dataset(file_list: list, use_cache: bool = True):
    """
    Process all audio files, extract features from each segment.
    
    Args:
        file_list: list of (filepath, label_index) tuples
        use_cache: if True, load from disk if features file exists
    
    Returns:
        X: np.ndarray of shape (num_samples, n_mels, time_steps, 1)
        y: np.ndarray of shape (num_samples,) — integer labels
    """
    # Check cache
    if use_cache and FEATURES_FILE.exists():
        logger.info(f"Loading cached features from {FEATURES_FILE}")
        data = np.load(FEATURES_FILE)
        return data["X"], data["y"]

    logger.info(f"Extracting features from {len(file_list)} files...")
    X_list = []
    y_list = []
    failed = 0

    for filepath, label in tqdm(file_list, desc="Extracting features", unit="file"):
        try:
            audio, sr = load_audio(filepath)
            if audio is None:
                failed += 1
                continue

            # Segment the track and extract features from each segment
            for segment, seg_idx in segment_audio(audio, sr):
                features = extract_features_from_audio(segment, sr)
                X_list.append(features)
                y_list.append(label)

        except Exception as e:
            logger.warning(f"Skipping {filepath}: {e}")
            failed += 1

    if failed > 0:
        logger.warning(f"Failed to process {failed}/{len(file_list)} files.")

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)

    logger.info(f"Feature dataset: X={X.shape}, y={y.shape}")

    # Save to cache
    FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FEATURES_FILE, X=X, y=y)
    logger.info(f"Features saved to {FEATURES_FILE}")

    return X, y


def normalize_features(X: np.ndarray) -> tuple:
    """
    Per-feature z-score normalization.
    Returns (X_normalized, mean, std).
    """
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1  # Prevent division by zero
    X_norm = (X - mean) / std
    return X_norm, mean, std


def extract_features_for_prediction(filepath: str) -> np.ndarray:
    """
    Extract features from a single audio file for prediction.
    Returns an array of shape (num_segments, n_mels, time_steps, 1).
    """
    audio, sr = load_audio(filepath)
    if audio is None:
        raise ValueError(f"Could not load audio: {filepath}")

    segments_features = []
    for segment, _ in segment_audio(audio, sr):
        features = extract_features_from_audio(segment, sr)
        segments_features.append(features)

    if not segments_features:
        # If audio is shorter than one segment, use the whole thing
        audio = pad_or_trim(audio, SAMPLES_PER_SEGMENT)
        features = extract_features_from_audio(audio, sr)
        segments_features.append(features)

    return np.array(segments_features, dtype=np.float32)
