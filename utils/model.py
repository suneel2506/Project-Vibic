"""
CNN model architecture for music genre classification.
"""

import logging

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from utils.config import (
    NUM_GENRES,
    LEARNING_RATE,
    MODEL_PATH,
    MODELS_DIR,
)

logger = logging.getLogger(__name__)


def build_cnn_model(input_shape: tuple, num_classes: int = NUM_GENRES) -> keras.Model:
    """
    Build a CNN model for Mel spectrogram-based genre classification.

    Architecture:
        4 × (Conv2D → BatchNorm → ReLU → MaxPool → Dropout)
        → Flatten
        → Dense(512) → Dense(256) → Dense(num_classes, softmax)

    Args:
        input_shape: shape of a single input sample, e.g. (128, 130, 1)
        num_classes: number of genre classes

    Returns:
        Compiled Keras model.
    """
    model = keras.Sequential(name="GenreClassifier")

    # ── Block 1 ────────────────────────────────
    model.add(layers.Input(shape=input_shape))
    model.add(layers.Conv2D(32, (3, 3), padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # ── Block 2 ────────────────────────────────
    model.add(layers.Conv2D(64, (3, 3), padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # ── Block 3 ────────────────────────────────
    model.add(layers.Conv2D(128, (3, 3), padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # ── Block 4 ────────────────────────────────
    model.add(layers.Conv2D(256, (3, 3), padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # ── Classifier Head ───────────────────────
    model.add(layers.Flatten())
    model.add(layers.Dense(512))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    model.add(layers.Dropout(0.5))

    model.add(layers.Dense(256))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    model.add(layers.Dropout(0.5))

    model.add(layers.Dense(num_classes, activation="softmax"))

    # ── Compile ────────────────────────────────
    optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    logger.info("Model built successfully.")
    model.summary(print_fn=logger.info)

    return model


def get_callbacks() -> list:
    """
    Return training callbacks:
    - EarlyStopping
    - ModelCheckpoint
    - ReduceLROnPlateau
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
    ]
    return callbacks


def load_trained_model(model_path: str = None) -> keras.Model:
    """Load a previously trained model from disk."""
    path = model_path or str(MODEL_PATH)
    logger.info(f"Loading model from {path}")
    model = keras.models.load_model(path)
    return model
