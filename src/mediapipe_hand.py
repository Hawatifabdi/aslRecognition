from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp

from src.feature_extractor import HandSample


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path("models/hand_landmarker.task")

HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]


def ensure_hand_landmarker_model(path: Path = MODEL_PATH) -> Path:
    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe hand landmarker model to {path}...")
    urllib.request.urlretrieve(MODEL_URL, path)
    return path


def draw_hand_landmarks(frame_bgr, hands: list[HandSample]):
    height, width = frame_bgr.shape[:2]
    for hand in hands:
        points = [(int(lm[0] * width), int(lm[1] * height)) for lm in hand.landmarks]
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame_bgr, points[start], points[end], (70, 180, 255), 2)
        for point in points:
            cv2.circle(frame_bgr, point, 3, (40, 220, 120), -1)
    return frame_bgr


class HandLandmarkerAdapter:
    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
    ):
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision.core import vision_task_running_mode
        from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarker, HandLandmarkerOptions

        running_mode = (
            vision_task_running_mode.VisionTaskRunningMode.IMAGE
            if static_image_mode
            else vision_task_running_mode.VisionTaskRunningMode.VIDEO
        )
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_hand_landmarker_model())),
            running_mode=running_mode,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self.static_image_mode = static_image_mode
        self._timestamp_ms = int(time.time() * 1000)

    def process(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        if self.static_image_mode:
            result = self.landmarker.detect(image)
        else:
            self._timestamp_ms += 33
            result = self.landmarker.detect_for_video(image, self._timestamp_ms)

        samples = []
        handedness = result.handedness or []
        for idx, landmarks in enumerate(result.hand_landmarks or []):
            label = "Unknown"
            score = 0.0
            if idx < len(handedness) and handedness[idx]:
                category = handedness[idx][0]
                label = category.category_name or "Unknown"
                score = float(category.score)
            coords = [(lm.x, lm.y, lm.z) for lm in landmarks]
            samples.append(HandSample(landmarks=coords, handedness=label, detection_score=score))

        samples.sort(key=lambda sample: sample.detection_score, reverse=True)
        return samples, result

    def close(self):
        self.landmarker.close()
