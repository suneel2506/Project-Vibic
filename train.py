"""
Main training script for the Music Genre Classifier.

Usage:
    python train.py
    python train.py --epochs 50
    python train.py --no-cache       # Force re-extract features
"""

import argparse
import logging
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.utils import to_categorical

from utils.config import (
    GENRES,
    NUM_GENRES,
    BATCH_SIZE,
    EPOCHS,
    TEST_SPLIT,
    VALIDATION_SPLIT,
    PLOTS_DIR,
    MODEL_PATH,
    setup_logging,
)
from utils.dataset import prepare_dataset
from utils.audio_processing import build_feature_dataset, normalize_features
from utils.model import build_cnn_model, get_callbacks

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the music genre classifier.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--no-cache", action="store_true", help="Force re-extraction of features")
    return parser.parse_args()


def plot_training_history(history, save_dir):
    """Save training accuracy and loss plots."""
    save_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history.history["accuracy"], label="Train", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Validation", linewidth=2)
    axes[0].set_title("Model Accuracy", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"], label="Train", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Validation", linewidth=2)
    axes[1].set_title("Model Loss", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / "training_history.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Training plots saved to {save_dir / 'training_history.png'}")


def plot_confusion_matrix(y_true, y_pred, save_dir):
    """Save a confusion matrix heatmap."""
    save_dir.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=GENRES,
        yticklabels=GENRES,
        linewidths=0.5,
    )
    plt.title("Confusion Matrix (Normalized)", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted Genre", fontsize=12)
    plt.ylabel("True Genre", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Confusion matrix saved to {save_dir / 'confusion_matrix.png'}")


def main():
    args = parse_args()
    setup_logging()

    logger.info("=" * 60)
    logger.info("  MUSIC GENRE CLASSIFIER — TRAINING PIPELINE")
    logger.info("=" * 60)

    # ── Step 1: Prepare Dataset ────────────────
    logger.info("\n📦 Step 1: Preparing dataset...")
    file_list = prepare_dataset()
    logger.info(f"   Total audio files: {len(file_list)}")

    # ── Step 2: Extract Features ───────────────
    logger.info("\n🎵 Step 2: Extracting features...")
    X, y = build_feature_dataset(file_list, use_cache=not args.no_cache)
    logger.info(f"   Features shape: {X.shape}")
    logger.info(f"   Labels shape:   {y.shape}")

    # ── Step 3: Normalize ──────────────────────
    logger.info("\n📊 Step 3: Normalizing features...")
    X, feat_mean, feat_std = normalize_features(X)

    # Save normalization stats for inference
    np.savez(
        str(MODEL_PATH).replace(".keras", "_norm_stats.npz"),
        mean=feat_mean,
        std=feat_std,
    )

    # ── Step 4: Split Data ─────────────────────
    logger.info("\n✂️  Step 4: Splitting data...")

    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SPLIT, random_state=42, stratify=y
    )

    # Second split: train / validation
    val_ratio = VALIDATION_SPLIT / (1 - TEST_SPLIT)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=42, stratify=y_temp
    )

    # One-hot encode labels
    y_train_cat = to_categorical(y_train, NUM_GENRES)
    y_val_cat = to_categorical(y_val, NUM_GENRES)
    y_test_cat = to_categorical(y_test, NUM_GENRES)

    logger.info(f"   Train:      {X_train.shape[0]} samples")
    logger.info(f"   Validation: {X_val.shape[0]} samples")
    logger.info(f"   Test:       {X_test.shape[0]} samples")

    # ── Step 5: Build Model ────────────────────
    logger.info("\n🏗️  Step 5: Building CNN model...")
    input_shape = X_train.shape[1:]  # (n_mels, time_steps, 1)
    model = build_cnn_model(input_shape, NUM_GENRES)

    # ── Step 6: Train ──────────────────────────
    logger.info(f"\n🚀 Step 6: Training for up to {args.epochs} epochs...")
    callbacks = get_callbacks()

    history = model.fit(
        X_train, y_train_cat,
        validation_data=(X_val, y_val_cat),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # ── Step 7: Evaluate ───────────────────────
    logger.info("\n📈 Step 7: Evaluating on test set...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test_cat, verbose=0)
    logger.info(f"   Test Loss:     {test_loss:.4f}")
    logger.info(f"   Test Accuracy: {test_accuracy:.4f} ({test_accuracy * 100:.1f}%)")

    # Classification report
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    report = classification_report(y_test, y_pred, target_names=GENRES, digits=3)
    logger.info(f"\n📋 Classification Report:\n{report}")

    # ── Step 8: Save Plots ─────────────────────
    logger.info("\n📊 Step 8: Saving plots...")
    plot_training_history(history, PLOTS_DIR)
    plot_confusion_matrix(y_test, y_pred, PLOTS_DIR)

    # ── Done ───────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info(f"  ✅ Training complete!")
    logger.info(f"  📁 Model saved to: {MODEL_PATH}")
    logger.info(f"  🎯 Test accuracy:  {test_accuracy * 100:.1f}%")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
