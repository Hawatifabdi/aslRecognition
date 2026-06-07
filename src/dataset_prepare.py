from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.feature_extractor import FEATURE_VECTOR_SIZE, hands_to_feature_vector, HandSample
from src.mediapipe_hand import HandLandmarkerAdapter


DEFAULT_LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["SPACE", "DELETE", "NOTHING"]


def download_kaggle(dataset_slug: str, dest_dir: Path) -> Path:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except Exception as exc:
        raise RuntimeError("Install kaggle and configure kaggle.json before using --kaggle.") from exc

    api = KaggleApi()
    api.authenticate()
    dest_dir.mkdir(parents=True, exist_ok=True)
    api.dataset_download_files(dataset_slug, path=str(dest_dir), unzip=False, quiet=False)

    zip_files = sorted(dest_dir.glob("*.zip"))
    if not zip_files:
        raise RuntimeError("Kaggle download finished, but no zip file was found.")
    return zip_files[0]


def extract_zip(zip_path: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(out_dir)
    return out_dir


def iter_images(base_dir: Path):
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    for root, _, files in os.walk(base_dir):
        for filename in files:
            path = Path(root) / filename
            if path.suffix.lower() in extensions:
                yield path


def infer_label(image_path: Path, allowed_labels: set[str] | None):
    parts = [part.upper() for part in image_path.parts]
    candidates = allowed_labels or set(DEFAULT_LABELS)
    for part in reversed(parts[:-1]):
        if part in candidates:
            return part
    return image_path.parent.name.upper()


def process_images_to_csv(
    image_root: Path,
    out_csv: Path,
    labels: list[str] | None = None,
    max_per_class: int | None = None,
    include_no_hand: bool = False,
):
    allowed_labels = {label.upper() for label in labels} if labels else None
    image_paths = sorted(iter_images(image_root))
    print(f"Found {len(image_paths):,} images under {image_root}")

    detector = HandLandmarkerAdapter(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.45,
    )

    counts: dict[str, int] = {}
    rows = []
    feature_cols = [f"f{i}" for i in range(FEATURE_VECTOR_SIZE)]

    try:
        for image_path in tqdm(image_paths, desc="Extracting landmarks"):
            label = infer_label(image_path, allowed_labels)
            if allowed_labels and label not in allowed_labels:
                continue
            if max_per_class is not None and counts.get(label, 0) >= max_per_class:
                continue

            image = cv2.imread(str(image_path))
            if image is None:
                continue

            hands, _ = detector.process(image)
            if not hands and not include_no_hand:
                continue

            vector = hands_to_feature_vector(hands) if hands else np.zeros(FEATURE_VECTOR_SIZE, dtype=np.float32)
            row = dict(zip(feature_cols, vector.tolist()))
            row["label"] = label
            row["source"] = str(image_path)
            row["hand_count"] = len(hands)
            row["detection_confidence"] = max((hand.detection_score for hand in hands), default=0.0)
            rows.append(row)
            counts[label] = counts.get(label, 0) + 1
    finally:
        detector.close()

    if not rows:
        raise RuntimeError("No training rows were created. Check the dataset path and label folders.")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Wrote {len(rows):,} rows to {out_csv}")
    print("Rows per class:")
    for label, count in sorted(counts.items()):
        print(f"  {label}: {count:,}")


def main():
    parser = argparse.ArgumentParser(description="Prepare a large image dataset for ASL landmark training.")
    parser.add_argument("--kaggle", help="Kaggle slug, for example grassknoted/asl-alphabet")
    parser.add_argument("--input-zip", help="Path to a zip archive containing class folders")
    parser.add_argument("--input-dir", help="Path to an extracted dataset containing class folders")
    parser.add_argument("--out-csv", default="dataset/landmarks.csv")
    parser.add_argument("--labels", nargs="*", default=None, help="Labels to include. Default: A-Z SPACE DELETE NOTHING")
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional cap for faster experiments.")
    parser.add_argument("--include-no-hand", action="store_true", help="Keep rows where MediaPipe finds no hand.")
    args = parser.parse_args()

    tmpdir = None
    try:
        if args.kaggle:
            tmpdir = Path(tempfile.mkdtemp())
            zip_path = download_kaggle(args.kaggle, tmpdir)
            image_root = extract_zip(zip_path, tmpdir / "extracted")
        elif args.input_zip:
            tmpdir = Path(tempfile.mkdtemp())
            image_root = extract_zip(Path(args.input_zip), tmpdir / "extracted")
        elif args.input_dir:
            image_root = Path(args.input_dir)
        else:
            parser.error("Provide one of --kaggle, --input-zip, or --input-dir.")

        labels = [label.upper() for label in args.labels] if args.labels else DEFAULT_LABELS
        process_images_to_csv(
            image_root=image_root,
            out_csv=Path(args.out_csv),
            labels=labels,
            max_per_class=args.max_per_class,
            include_no_hand=args.include_no_hand,
        )
    finally:
        if tmpdir and tmpdir.exists():
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
