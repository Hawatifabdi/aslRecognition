# Real-Time Sign Language Recognition System

Portfolio-ready Streamlit application for real-time American Sign Language alphabet recognition. It uses MediaPipe Hands to extract 21 hand landmarks, trains both a Random Forest baseline and a neural-network classifier, then runs webcam inference with confidence scores, smoothing, a word builder, prediction history, and browser text-to-speech.

## Larger Dataset

Use Kaggle's ASL Alphabet dataset: `grassknoted/asl-alphabet`.

It is commonly listed as a large ASL alphabet image dataset with about 87,000 200x200 images across 29 classes: A-Z plus `SPACE`, `DELETE`, and `NOTHING`.

This project converts those images into MediaPipe landmark vectors, so inference is fast enough for webcam use.

## Folder Structure

```text
SignLanguageRecognition/
├── dataset/
├── models/
├── notebooks/
├── reports/
├── src/
│   ├── dataset_prepare.py
│   ├── feature_extractor.py
│   ├── hand_detector.py
│   ├── predict.py
│   ├── train_model.py
│   └── ui.py
├── app.py
├── requirements.txt
└── README.md
```

## Exact Setup

Use Python 3.10 or 3.11 for the smoothest MediaPipe/TensorFlow compatibility.

```bash
cd /home/kali/Desktop/asl
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

If your machine does not have `python3.11`, install it first or create the environment with Python 3.10.

## Kaggle Credentials

1. Create a Kaggle account.
2. Open Account settings.
3. Create an API token.
4. Put `kaggle.json` here:

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

## Prepare The Large Dataset

Full dataset:

```bash
python -m src.dataset_prepare \
  --kaggle grassknoted/asl-alphabet \
  --out-csv dataset/landmarks.csv
```

Faster first experiment with 500 images per class:

```bash
python -m src.dataset_prepare \
  --kaggle grassknoted/asl-alphabet \
  --out-csv dataset/landmarks.csv \
  --max-per-class 500
```

If you already downloaded and extracted the dataset:

```bash
python -m src.dataset_prepare \
  --input-dir /path/to/asl_alphabet_train \
  --out-csv dataset/landmarks.csv
```

Train only A-E for a quick demo:

```bash
python -m src.dataset_prepare \
  --input-dir /path/to/asl_alphabet_train \
  --out-csv dataset/landmarks.csv \
  --labels A B C D E \
  --max-per-class 1000
```

## Train The Models

```bash
python -m src.train_model \
  --data-csv dataset/landmarks.csv \
  --out-dir models \
  --report-dir reports
```

Outputs:

```text
models/rf_model.joblib
models/nn_model.joblib
models/labels.txt
models/metadata.json
reports/random_forest_metrics.json
reports/neural_network_metrics.json
reports/*_confusion_matrix.csv
```

Optional TensorFlow/Keras model, if TensorFlow installs on your Python version:

```bash
pip install tensorflow
python -m src.train_model --data-csv dataset/landmarks.csv --keras
```

## Run The App

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, start the webcam, and sign in front of the camera.

## How To Use

- `Detected Sign` shows the smoothed live prediction.
- `Confidence` must pass the threshold before a letter can be added.
- `Add` appends the current sign to the generated text.
- `Delete` removes the last character.
- `Clear` resets the generated text and history.
- `Speak` reads the generated text using browser text-to-speech.
- `Capture` saves your current webcam landmark sample into `dataset/landmarks.csv` for personalization.

## Notes For Best Results

- Collect your own samples after training on Kaggle. Webcam conditions are different from the dataset.
- Add samples with different lighting, backgrounds, hand distances, and camera angles.
- Static ASL letters work best. `J` and `Z` involve motion in real ASL, so a frame-by-frame static classifier is limited for those signs.
- If accuracy is high on reports but weak on your webcam, gather personal samples and retrain.
