from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_dataset(csv_path: str | Path):
    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        raise ValueError("CSV must contain a label column.")

    feature_cols = sorted(
        [col for col in df.columns if col.startswith("f")],
        key=lambda col: int(col[1:]) if col[1:].isdigit() else 10_000,
    )
    if not feature_cols:
        raise ValueError("CSV must contain feature columns named f0, f1, ...")

    df = df.dropna(subset=["label"])
    X = df[feature_cols].astype("float32").values
    y = df["label"].astype(str).str.upper().values
    return X, y, feature_cols


def save_report(report_dir: Path, name: str, y_true, y_pred, labels):
    report_dir.mkdir(parents=True, exist_ok=True)
    report = classification_report(y_true, y_pred, target_names=labels, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred).tolist()
    payload = {
        "accuracy": accuracy_score(y_true, y_pred),
        "classification_report": report,
        "confusion_matrix": matrix,
        "labels": labels,
    }
    (report_dir / f"{name}_metrics.json").write_text(json.dumps(payload, indent=2))
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(report_dir / f"{name}_confusion_matrix.csv")
    return payload


def train_random_forest(X_train, y_train, seed: int):
    model = RandomForestClassifier(
        n_estimators=350,
        max_depth=None,
        min_samples_leaf=1,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )
    model.fit(X_train, y_train)
    return model


def train_neural_network(X_train, y_train, seed: int, max_iter: int):
    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(256, 128, 64),
                    activation="relu",
                    alpha=0.0005,
                    batch_size=256,
                    learning_rate_init=0.001,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=12,
                    max_iter=max_iter,
                    random_state=seed,
                    verbose=True,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    return model


def maybe_train_keras(X_train, y_train, X_test, y_test, labels, out_dir: Path, epochs: int, seed: int):
    try:
        import tensorflow as tf
    except Exception as exc:
        print(f"TensorFlow unavailable; skipping Keras model. Reason: {exc}")
        return None

    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(X_train.shape[1],)),
            tf.keras.layers.Normalization(),
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(len(labels), activation="softmax"),
        ]
    )
    model.layers[0].adapt(X_train)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=epochs, batch_size=256)
    model.save(out_dir / "keras_model")
    return model


def main():
    parser = argparse.ArgumentParser(description="Train ASL landmark classifiers.")
    parser.add_argument("--data-csv", default="dataset/landmarks.csv")
    parser.add_argument("--out-dir", default="models")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=120)
    parser.add_argument("--keras", action="store_true", help="Also train a TensorFlow/Keras model when available.")
    parser.add_argument("--keras-epochs", type=int, default=30)
    args = parser.parse_args()

    X, y, feature_cols = load_dataset(args.data_csv)
    encoder = LabelEncoder()
    y_enc = encoder.fit_transform(y)
    labels = encoder.classes_.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_enc,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y_enc,
    )

    out_dir = Path(args.out_dir)
    report_dir = Path(args.report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training on {len(X_train):,} samples; testing on {len(X_test):,} samples.")
    print(f"Classes: {', '.join(labels)}")

    rf = train_random_forest(X_train, y_train, args.seed)
    rf_pred = rf.predict(X_test)
    rf_report = save_report(report_dir, "random_forest", y_test, rf_pred, labels)
    joblib.dump({"model": rf, "labels": labels, "feature_cols": feature_cols}, out_dir / "rf_model.joblib")
    print(f"Random Forest accuracy: {rf_report['accuracy']:.4f}")

    nn = train_neural_network(X_train, y_train, args.seed, args.max_iter)
    nn_pred = nn.predict(X_test)
    nn_report = save_report(report_dir, "neural_network", y_test, nn_pred, labels)
    joblib.dump({"model": nn, "labels": labels, "feature_cols": feature_cols}, out_dir / "nn_model.joblib")
    print(f"Neural Network accuracy: {nn_report['accuracy']:.4f}")

    (out_dir / "labels.txt").write_text("\n".join(labels) + "\n")
    metadata = {
        "labels": labels,
        "samples": int(len(X)),
        "features": len(feature_cols),
        "random_forest_accuracy": rf_report["accuracy"],
        "neural_network_accuracy": nn_report["accuracy"],
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    if args.keras:
        maybe_train_keras(X_train, y_train, X_test, y_test, labels, out_dir, args.keras_epochs, args.seed)


if __name__ == "__main__":
    main()
