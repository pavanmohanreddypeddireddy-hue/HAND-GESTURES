"""
Utilities for turning MediaPipe hand landmarks into gesture predictions.

Two prediction paths are supported:
1. Trained model path (model/model.h5) - used automatically if present.
   Train it with train.py once you have a labeled landmark dataset in dataset/.
2. Rule-based fallback - a small geometric heuristic covering a usable subset
   of letters/digits so the app is fully demoable before you train a model.

Landmarks are the 21 MediaPipe hand points, each as {x, y, z} in normalized
[0,1] image coordinates.
"""

import json
import math
import os

import numpy as np

from config import Config

# MediaPipe hand landmark indices
WRIST = 0
THUMB_TIP, THUMB_IP, THUMB_MCP = 4, 3, 2
INDEX_TIP, INDEX_PIP, INDEX_MCP = 8, 6, 5
MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP = 12, 10, 9
RING_TIP, RING_PIP, RING_MCP = 16, 14, 13
PINKY_TIP, PINKY_PIP, PINKY_MCP = 20, 18, 17

FINGER_TIPS = [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
FINGER_PIPS = [INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP]
FINGER_NAMES = ["index", "middle", "ring", "pinky"]


def _dist(a, b):
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def normalize_landmarks(landmarks):
    """Translate to wrist-origin and scale-normalize so the feature vector
    is invariant to hand position/size in frame. Returns a flat 63-d vector."""
    wrist = landmarks[WRIST]
    scale = _dist(landmarks[WRIST], landmarks[MIDDLE_MCP]) or 1e-6
    feats = []
    for lm in landmarks:
        feats.append((lm["x"] - wrist["x"]) / scale)
        feats.append((lm["y"] - wrist["y"]) / scale)
        feats.append((lm.get("z", 0.0) - wrist.get("z", 0.0)) / scale)
    return np.array(feats, dtype=np.float32)


def _finger_states(landmarks):
    """Return dict of finger -> extended (True) / curled (False), plus thumb."""
    states = {}
    for name, tip, pip in zip(FINGER_NAMES, FINGER_TIPS, FINGER_PIPS):
        states[name] = landmarks[tip]["y"] < landmarks[pip]["y"]  # image y grows downward

    # Thumb: compare tip x-distance from palm vs ip, relative to handedness-agnostic spread
    thumb_extended = _dist(landmarks[THUMB_TIP], landmarks[PINKY_MCP]) > _dist(
        landmarks[THUMB_IP], landmarks[PINKY_MCP]
    )
    states["thumb"] = thumb_extended
    return states


def rule_based_predict(landmarks):
    """Very small heuristic gesture set, useful for demo purposes without a
    trained model. Extend this table (or better: train a real model with
    train.py) for full A-Z/0-9 coverage."""
    s = _finger_states(landmarks)
    extended = [s["thumb"], s["index"], s["middle"], s["ring"], s["pinky"]]
    count = sum(extended)

    # A few clear, distinguishable heuristic shapes
    if count == 0:
        return "A", 0.75  # closed fist ~ ASL 'A'/'S' shape family
    if extended == [False, True, False, False, False]:
        return "D", 0.7  # index only
    if extended == [False, True, True, False, False]:
        return "V", 0.75  # peace sign / index+middle
    if extended == [True, True, False, False, False]:
        return "L", 0.7  # thumb + index (L shape)
    if count == 5:
        return "B", 0.7  # open palm
    if extended == [False, False, False, False, True]:
        return "I", 0.7  # pinky only
    if extended == [True, False, False, False, True]:
        return "Y", 0.7  # thumb + pinky

    return "?", 0.3


class GestureClassifier:
    """Wraps a trained Keras model if available, else falls back to rules."""

    def __init__(self):
        self.model = None
        self.labels = None
        self._try_load_model()

    def _try_load_model(self):
        try:
            if os.path.exists(Config.MODEL_PATH) and os.path.exists(Config.LABELS_PATH):
                import tensorflow as tf  # imported lazily; heavy dependency
                self.model = tf.keras.models.load_model(Config.MODEL_PATH)
                with open(Config.LABELS_PATH) as f:
                    self.labels = json.load(f)
        except Exception as exc:  # noqa: BLE001
            print(f"[GestureClassifier] Could not load trained model, using rule-based fallback: {exc}")
            self.model = None

    def predict(self, landmarks):
        """landmarks: list of 21 dicts with x, y, z. Returns (label, confidence)."""
        if self.model is not None and self.labels is not None:
            features = normalize_landmarks(landmarks).reshape(1, -1)
            probs = self.model.predict(features, verbose=0)[0]
            idx = int(np.argmax(probs))
            return self.labels[idx], float(probs[idx])
        return rule_based_predict(landmarks)


classifier = GestureClassifier()
