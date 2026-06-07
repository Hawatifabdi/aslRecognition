from __future__ import annotations

from collections import Counter, deque
from pathlib import Path

import joblib
import numpy as np


class Predictor:
    def __init__(self, model_dir="models", which="nn", threshold=0.8, smoothing=7):
        self.model_dir = Path(model_dir)
        self.which = which
        self.threshold = float(threshold)
        self.smoothing = max(1, int(smoothing))
        self.buffer = deque(maxlen=self.smoothing)
        self.models = self._load_models()

    @property
    def available_models(self):
        return sorted(self.models.keys())

    @property
    def is_ready(self):
        return bool(self.models)

    def _load_models(self):
        models = {}
        for name, filename in (("rf", "rf_model.joblib"), ("nn", "nn_model.joblib")):
            path = self.model_dir / filename
            if path.exists():
                models[name] = joblib.load(path)

        keras_path = self.model_dir / "keras_model"
        if keras_path.exists():
            try:
                import tensorflow as tf

                models["keras"] = {"model": tf.keras.models.load_model(keras_path), "labels": self._labels()}
            except Exception:
                pass
        return models

    def _labels(self):
        labels_path = self.model_dir / "labels.txt"
        if labels_path.exists():
            return [line.strip() for line in labels_path.read_text().splitlines() if line.strip()]
        return None

    def _raw_probs(self, feature_vector):
        if not self.models:
            return None, None

        model_key = self.which if self.which in self.models else next(iter(self.models))
        payload = self.models[model_key]
        vector = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)

        if model_key == "keras":
            probs = payload["model"].predict(vector, verbose=0)[0]
            labels = payload["labels"]
        else:
            probs = payload["model"].predict_proba(vector)[0]
            labels = payload["labels"]
        return np.asarray(probs, dtype=np.float32), labels

    def predict(self, feature_vector):
        if feature_vector is None or not np.any(feature_vector):
            self.buffer.clear()
            return "Unknown", 0.0

        probs, labels = self._raw_probs(feature_vector)
        if probs is None or labels is None:
            return "No model", 0.0

        idx = int(np.argmax(probs))
        label = str(labels[idx])
        confidence = float(probs[idx])
        self.buffer.append((label, confidence))

        winner = Counter(label for label, _ in self.buffer).most_common(1)[0][0]
        winner_confidences = [conf for pred, conf in self.buffer if pred == winner]
        smoothed_confidence = float(np.mean(winner_confidences))

        if smoothed_confidence < self.threshold:
            return "Unknown", smoothed_confidence
        return winner, smoothed_confidence
