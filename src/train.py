"""
GPU-Accelerated Traffic Sign Detection — Training Pipeline
===========================================================
Trains a CNN on the German Traffic Sign Recognition Benchmark (GTSRB)
using TensorFlow with CUDA-accelerated GPU computation.

Hardware targets:
    • NVIDIA Tesla T4 (Kaggle)   — primary training environment
    • Intel UHD Graphics (local) — profiling via Intel VTune

Usage:
    python train.py --data_dir /path/to/gtsrb --epochs 20 --batch_size 32
"""

import os
import argparse
import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
IMG_SIZE = (32, 32)
NUM_CHANNELS = 3
VALIDATION_SPLIT = 0.2
RANDOM_STATE = 42


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train a CNN for traffic sign classification on GTSRB."
    )
    parser.add_argument(
        "--data_dir", type=str, required=True,
        help="Root directory of the GTSRB dataset (contains Train.csv, Test.csv)"
    )
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument(
        "--gpu", type=str, default="0",
        help="Comma-separated GPU IDs to use (e.g. '0' or '0,1')"
    )
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Data loading & preprocessing
# ──────────────────────────────────────────────────────────────────────────────
def load_images(dataframe: pd.DataFrame, base_path: str):
    """
    Load and resize images from disk based on a GTSRB-format DataFrame.

    Parameters
    ----------
    dataframe : pd.DataFrame
        Must contain 'Path' and 'ClassId' columns.
    base_path : str
        Root directory where image sub-folders reside.

    Returns
    -------
    images : np.ndarray of shape (N, 32, 32, 3)
    labels : np.ndarray of shape (N,)
    """
    images, labels = [], []
    for _, row in dataframe.iterrows():
        img_path = os.path.join(base_path, row["Path"])
        img = cv2.imread(img_path)
        img = cv2.resize(img, IMG_SIZE)
        images.append(img)
        labels.append(row["ClassId"])
    return np.array(images), np.array(labels)


def build_augmenter() -> ImageDataGenerator:
    """Return an ImageDataGenerator with real-time data augmentation."""
    return ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )


# ──────────────────────────────────────────────────────────────────────────────
# Model architecture
# ──────────────────────────────────────────────────────────────────────────────
def build_model(num_classes: int) -> Sequential:
    """
    Build a compact CNN for traffic sign classification.

    Architecture
    ------------
    Conv2D(32) → MaxPool → Dropout(0.25)
    Conv2D(64) → MaxPool → Dropout(0.25)
    Flatten → Dense(128) → Dropout(0.5) → Softmax(num_classes)

    Total params: ~320 K (1.22 MB)
    """
    model = Sequential([
        Conv2D(32, (3, 3), activation="relu", input_shape=(*IMG_SIZE, NUM_CHANNELS)),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # GPU visibility
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    gpus = tf.config.list_physical_devices("GPU")
    print(f"[INFO] GPUs available: {len(gpus)}  →  {[g.name for g in gpus]}")

    # ── Load dataset ──────────────────────────────────────────────────────
    train_csv = os.path.join(args.data_dir, "Train.csv")
    test_csv = os.path.join(args.data_dir, "Test.csv")

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    num_classes = train_df["ClassId"].nunique()

    print(f"[INFO] Classes: {num_classes}")
    print(f"[INFO] Train samples: {len(train_df)}  |  Test samples: {len(test_df)}")

    X_train, y_train = load_images(train_df, args.data_dir)
    X_test, y_test = load_images(test_df, args.data_dir)

    # Normalize pixel values to [0, 1]
    X_train = X_train / 255.0
    X_test = X_test / 255.0

    print(f"[INFO] Train shape: {X_train.shape}  |  Test shape: {X_test.shape}")

    # ── Train/validation split ────────────────────────────────────────────
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=VALIDATION_SPLIT,
        random_state=RANDOM_STATE,
    )

    # ── Data augmentation ─────────────────────────────────────────────────
    datagen = build_augmenter()

    # ── Build & train ─────────────────────────────────────────────────────
    model = build_model(num_classes)
    model.summary()

    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=args.batch_size),
        validation_data=(X_val, y_val),
        epochs=args.epochs,
    )

    # ── Evaluate ──────────────────────────────────────────────────────────
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n[RESULT] Test accuracy: {test_acc:.4f}  |  Test loss: {test_loss:.4f}")

    return history


if __name__ == "__main__":
    main()
