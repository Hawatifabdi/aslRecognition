from __future__ import annotations

import cv2
import mediapipe as mp

from src.feature_extractor import HandSample
from src.mediapipe_hand import HandLandmarkerAdapter, draw_hand_landmarks


HAS_CLASSIC_SOLUTIONS = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
if HAS_CLASSIC_SOLUTIONS:
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles


class HandDetector:
    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
    ):
        self.uses_classic = HAS_CLASSIC_SOLUTIONS
        if self.uses_classic:
            self.hands = mp_hands.Hands(
                static_image_mode=static_image_mode,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            self.hands = HandLandmarkerAdapter(
                static_image_mode=static_image_mode,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )

    def process(self, frame_bgr, draw: bool = True):
        if not self.uses_classic:
            annotated = frame_bgr.copy()
            samples, results = self.hands.process(frame_bgr)
            if draw:
                draw_hand_landmarks(annotated, samples)
            return annotated, samples, results

        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.hands.process(img_rgb)
        annotated = frame_bgr.copy()
        samples: list[HandSample] = []

        hand_landmarks = results.multi_hand_landmarks or []
        handedness = results.multi_handedness or []
        for idx, landmarks_proto in enumerate(hand_landmarks):
            label = "Unknown"
            score = 0.0
            if idx < len(handedness) and handedness[idx].classification:
                classification = handedness[idx].classification[0]
                label = classification.label
                score = float(classification.score)

            if draw:
                mp_drawing.draw_landmarks(
                    annotated,
                    landmarks_proto,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

            landmarks = [(lm.x, lm.y, lm.z) for lm in landmarks_proto.landmark]
            samples.append(HandSample(landmarks=landmarks, handedness=label, detection_score=score))

        samples.sort(key=lambda sample: sample.detection_score, reverse=True)
        return annotated, samples, results

    def close(self):
        self.hands.close()


def draw_status(frame, prediction: str, confidence: float, threshold: float, hand_count: int):
    color = (24, 185, 96) if confidence >= threshold and prediction != "Unknown" else (40, 140, 255)
    text = f"{prediction}  {confidence * 100:.1f}%  hands:{hand_count}"
    cv2.rectangle(frame, (8, 8), (420, 54), (20, 20, 20), -1)
    cv2.putText(frame, text, (18, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return frame
