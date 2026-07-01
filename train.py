"""
Train a gesture recognition model from labeled hand-landmark data.

Expected input: dataset/landmarks.csv with columns
    label, x0, y0, z0, x1, y1, z1, ..., x20, y20, z20
(i.e. 63 landmark features + 1 label column, one row per captured sample)

Use scripts/capture_landmarks.py to build this CSV from your webcam,
or generate it from any ASL landmark dataset you already have.

Usage:
    python train.py --data dataset/landmarks.csv --epochs 50
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from config import Config


def build_model(input_dim, num_classes):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset/landmarks.csv")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if not os.path.exists(args.data):
        raise SystemExit(
            f"Dataset not found at {args.data}.\n"
            "Capture data first with scripts/capture_landmarks.py, "
            "or point --data at your own landmarks CSV."
        )

    df = pd.read_csv(args.data)
    X = df.drop(columns=["label"]).values.astype(np.float32)
    y_raw = df["label"].astype(str).values

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_model(X.shape[1], len(encoder.classes_))
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=2,
    )

    os.makedirs(os.path.dirname(Config.MODEL_PATH), exist_ok=True)
    model.save(Config.MODEL_PATH)
    with open(Config.LABELS_PATH, "w") as f:
        json.dump(list(encoder.classes_), f)

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nFinal test accuracy: {test_acc:.4f}")
    print(f"Model saved to {Config.MODEL_PATH}")
    print(f"Labels saved to {Config.LABELS_PATH}")

    # Save training curves for the report
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(history.history["accuracy"], label="train")
        axes[0].plot(history.history["val_accuracy"], label="val")
        axes[0].set_title("Accuracy")
        axes[0].legend()
        axes[1].plot(history.history["loss"], label="train")
        axes[1].plot(history.history["val_loss"], label="val")
        axes[1].set_title("Loss")
        axes[1].legend()
        os.makedirs("dataset/reports", exist_ok=True)
        fig.savefig("dataset/reports/training_curves.png")
        print("Training curves saved to dataset/reports/training_curves.png")
    except Exception as exc:  # noqa: BLE001
        print(f"Skipped plotting (matplotlib issue): {exc}")


if __name__ == "__main__":
    main()
