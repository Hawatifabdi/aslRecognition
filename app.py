from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

from src.feature_extractor import FEATURE_VECTOR_SIZE, hands_to_feature_vector
from src.hand_detector import HandDetector, draw_status
from src.predict import Predictor
from src.ui import inject_styles, layout_sidebar, metric_panel, word_panel


RTC_CONFIGURATION = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
DATASET_CSV = Path("dataset/landmarks.csv")


class SignVideoProcessor(VideoProcessorBase):
    def __init__(self, model_choice: str, threshold: float, smoothing: int):
        self.detector = HandDetector(max_num_hands=2)
        self.predictor = Predictor(which=model_choice, threshold=threshold, smoothing=smoothing)
        self.lock = threading.Lock()
        self.latest_prediction = "No model" if not self.predictor.is_ready else "Unknown"
        self.latest_confidence = 0.0
        self.latest_hand_count = 0
        self.latest_feature_vector = np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)
        self.latest_hand_confidence = 0.0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        annotated, hands, _ = self.detector.process(image, draw=True)
        feature_vector = hands_to_feature_vector(hands)
        prediction, confidence = self.predictor.predict(feature_vector)
        hand_confidence = max((hand.detection_score for hand in hands), default=0.0)

        with self.lock:
            self.latest_prediction = prediction
            self.latest_confidence = confidence
            self.latest_hand_count = len(hands)
            self.latest_feature_vector = feature_vector
            self.latest_hand_confidence = hand_confidence

        draw_status(annotated, prediction, confidence, self.predictor.threshold, len(hands))
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


def append_landmark_sample(feature_vector, label: str):
    DATASET_CSV.parent.mkdir(parents=True, exist_ok=True)
    row = {f"f{i}": float(value) for i, value in enumerate(feature_vector)}
    row["label"] = label.upper()
    row["source"] = "webcam_capture"
    row["hand_count"] = 1 if np.any(feature_vector) else 0
    row["detection_confidence"] = np.nan
    pd.DataFrame([row]).to_csv(DATASET_CSV, mode="a", index=False, header=not DATASET_CSV.exists())


def load_metadata():
    path = Path("models/metadata.json")
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def speak_text(text: str):
    safe_text = json.dumps(text)
    components.html(
        f"""
        <script>
        const text = {safe_text};
        if (text.trim().length > 0) {{
          const utterance = new SpeechSynthesisUtterance(text);
          utterance.rate = 0.95;
          window.speechSynthesis.cancel();
          window.speechSynthesis.speak(utterance);
        }}
        </script>
        """,
        height=0,
    )


def get_processor(ctx):
    return getattr(ctx, "video_processor", None) or getattr(ctx, "video_transformer", None)


def main():
    st.set_page_config(page_title="Real-Time ASL Recognition", page_icon="ASL", layout="wide")
    inject_styles()

    probe = Predictor()
    threshold, model_choice, smoothing = layout_sidebar(probe.available_models)

    if "word" not in st.session_state:
        st.session_state.word = ""
    if "history" not in st.session_state:
        st.session_state.history = []

    st.title("Real-Time Sign Language Recognition")
    st.caption("MediaPipe hand landmarks + trained ASL classifier + live word builder")

    metadata = load_metadata()
    if metadata:
        st.info(
            f"Loaded model trained on {metadata['samples']:,} samples across {len(metadata['labels'])} classes. "
            f"NN accuracy: {metadata.get('neural_network_accuracy', 0) * 100:.1f}%."
        )
    else:
        st.warning("No trained model found yet. Prepare the dataset and train first, then rerun this app.")

    left, right = st.columns([1.65, 1], gap="large")

    with left:
        st.subheader("Webcam")
        ctx = webrtc_streamer(
            key=f"asl-{model_choice}-{threshold}-{smoothing}",
            rtc_configuration=RTC_CONFIGURATION,
            video_processor_factory=lambda: SignVideoProcessor(model_choice, threshold, smoothing),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

        st.subheader("Collect Extra Samples")
        collect_cols = st.columns([1, 1, 2])
        label = collect_cols[0].selectbox("Label", list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["SPACE", "DELETE", "NOTHING"])
        if collect_cols[1].button("Capture", use_container_width=True):
            processor = get_processor(ctx)
            if processor is None:
                st.warning("Start the webcam before capturing samples.")
            else:
                with processor.lock:
                    vector = processor.latest_feature_vector.copy()
                if not np.any(vector):
                    st.warning("No hand landmarks detected in the latest frame.")
                else:
                    append_landmark_sample(vector, label)
                    st.success(f"Saved one {label} sample to {DATASET_CSV}.")
        collect_cols[2].caption("Use this to add your own lighting, skin tone, camera, and background examples.")

    with right:
        st.subheader("Live Prediction")
        processor = get_processor(ctx)
        prediction = "Start webcam"
        confidence = 0.0
        hand_count = 0
        hand_confidence = 0.0
        if processor is not None:
            with processor.lock:
                prediction = processor.latest_prediction
                confidence = processor.latest_confidence
                hand_count = processor.latest_hand_count
                hand_confidence = processor.latest_hand_confidence

        m1, m2 = st.columns(2)
        with m1:
            metric_panel("Detected Sign", prediction)
        with m2:
            metric_panel("Confidence", f"{confidence * 100:.1f}%")

        m3, m4 = st.columns(2)
        with m3:
            metric_panel("Hands", str(hand_count))
        with m4:
            metric_panel("Hand Score", f"{hand_confidence * 100:.1f}%")

        st.subheader("Generated Text")
        word_panel(st.session_state.word)

        c1, c2, c3, c4 = st.columns(4)
        if c1.button("Add", use_container_width=True):
            if confidence >= threshold and prediction not in {"Unknown", "No model", "Start webcam"}:
                token = " " if prediction == "SPACE" else prediction
                if prediction == "DELETE":
                    st.session_state.word = st.session_state.word[:-1]
                elif prediction != "NOTHING":
                    st.session_state.word += token
                st.session_state.history.append(
                    {"time": time.strftime("%H:%M:%S"), "prediction": prediction, "confidence": confidence}
                )
            else:
                st.warning("Prediction is below the confidence threshold.")
        if c2.button("Delete", use_container_width=True):
            st.session_state.word = st.session_state.word[:-1]
        if c3.button("Clear", use_container_width=True):
            st.session_state.word = ""
            st.session_state.history = []
        if c4.button("Speak", use_container_width=True):
            speak_text(st.session_state.word)

        st.subheader("Prediction History")
        if st.session_state.history:
            st.dataframe(pd.DataFrame(st.session_state.history[-20:]).iloc[::-1], use_container_width=True, hide_index=True)
        else:
            st.caption("Add a confident prediction to start the history.")


if __name__ == "__main__":
    main()
