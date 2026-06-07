from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


LANDMARKS_PER_HAND = 21
VALUES_PER_LANDMARK = 3
HAND_VECTOR_SIZE = LANDMARKS_PER_HAND * VALUES_PER_LANDMARK
MAX_HANDS = 2
FEATURE_VECTOR_SIZE = HAND_VECTOR_SIZE * MAX_HANDS


@dataclass(frozen=True)
class HandSample:
    landmarks: Sequence[Sequence[float]]
    handedness: str = "Unknown"
    detection_score: float = 0.0


def _as_landmark_array(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.shape != (LANDMARKS_PER_HAND, VALUES_PER_LANDMARK):
        return np.zeros((LANDMARKS_PER_HAND, VALUES_PER_LANDMARK), dtype=np.float32)
    return arr


def landmarks_to_vector(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    """Convert 21 MediaPipe (x, y, z) landmarks into a normalized vector."""
    arr = _as_landmark_array(landmarks)
    if not np.any(arr):
        return np.zeros(HAND_VECTOR_SIZE, dtype=np.float32)

    wrist = arr[0]
    centered = arr - wrist

    # Scale by the largest x/y spread. This keeps shape while reducing camera-distance effects.
    xy = centered[:, :2]
    scale = float(np.max(np.linalg.norm(xy, axis=1)))
    if scale > 1e-6:
        centered = centered / scale

    return centered.reshape(-1).astype(np.float32)


def combine_two_hands(hand_vectors: Iterable[np.ndarray]) -> np.ndarray:
    """Return a stable 126-value vector: first hand + second hand or zero padding."""
    vectors = list(hand_vectors)[:MAX_HANDS]
    clean_vectors = []
    for vector in vectors:
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.size != HAND_VECTOR_SIZE:
            vector = np.zeros(HAND_VECTOR_SIZE, dtype=np.float32)
        clean_vectors.append(vector)

    while len(clean_vectors) < MAX_HANDS:
        clean_vectors.append(np.zeros(HAND_VECTOR_SIZE, dtype=np.float32))

    return np.concatenate(clean_vectors).astype(np.float32)


def hands_to_feature_vector(hands: Sequence[HandSample | Sequence[Sequence[float]]]) -> np.ndarray:
    """Convert detected hands into one fixed-length model input vector."""
    vectors = []
    for hand in hands[:MAX_HANDS]:
        landmarks = hand.landmarks if isinstance(hand, HandSample) else hand
        vectors.append(landmarks_to_vector(landmarks))
    return combine_two_hands(vectors)
