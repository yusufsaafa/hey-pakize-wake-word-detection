# Hey Pakize Wake Word Detection

A lightweight machine-learning project for detecting the exact Turkish wake phrase **“Hey Pakize”** from microphone or audio-file input. The repository covers data preparation, audio augmentation, handcrafted acoustic feature extraction, classical ML training, threshold calibration, real-time inference, and a desktop GUI.

> This is an educational speech-processing project, not a production-grade voice assistant or biometric identification system.

## Highlights

- Real-time microphone listening with voice-activity and noise filtering.
- Exact-phrase classifier designed to reject similar phrases and hard negatives.
- MFCC, delta, delta-delta, zero-crossing rate, RMS, and spectral-centroid features.
- Model comparison with Logistic Regression, Linear SVM, and Random Forest.
- Grid-search hyperparameter tuning and F1-based model selection.
- Desktop Tkinter interface with live status, confidence feedback, and optional text-to-speech.
- Command-line prediction for WAV, MP3, or FLAC files with optional JSON output.
- Included evaluation summaries, confusion matrices, t-SNE visualization, trained model bundles, and sample audio data.
- GitHub Actions workflow for syntax and lightweight unit checks.

## System Overview

![Project flowchart](project_flowchart.png)

The core pipeline is:

```text
Raw audio
   -> augmentation / hard-negative generation
   -> fixed-length 16 kHz preprocessing
   -> acoustic feature extraction
   -> model training and threshold calibration
   -> file, microphone, or GUI inference
```

## Repository Structure

```text
wakeword-project/
├── data/
│   ├── positive/                  # “Hey Pakize” recordings
│   └── negative/                  # Other speech and background sounds
├── models/
│   ├── exact_phrase_model.joblib  # Exact-phrase inference model
│   ├── wakeword_model.joblib      # Best comparison-pipeline model
│   ├── *_summary.txt              # Saved evaluation summaries
│   └── confusion_matrix_*.png
├── tests/
│   └── test_project_paths.py
├── augment_audio.py               # Audio augmentation pipeline
├── build_dataset.py               # Feature extraction and CSV creation
├── exact_phrase.py                # Temporal feature extraction and model helpers
├── generate_hard_negatives.py     # Confusable negative sample generation
├── generate_hey_negatives.py      # Similar-phrase negative generation
├── gui_wakeword.py                # Tkinter desktop application
├── inference_service.py           # Reusable file-inference service
├── predict_audio.py               # Single-file CLI inference
├── realtime_inference.py          # Live microphone inference
├── train_exact_phrase_model.py    # Exact-phrase classifier training
├── train_model.py                 # Model tuning and comparison
├── dataset.csv                    # Extracted feature dataset
├── project_flowchart.png
└── tsne_visualization.png
```

## Installation

Python **3.10 or newer** is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS, microphone access may need to be enabled under:

```text
System Settings -> Privacy & Security -> Microphone
```

Some systems may require PortAudio before installing `sounddevice`:

```bash
brew install portaudio
```

## Run the Desktop GUI

```bash
python gui_wakeword.py
```

Press **Start Listening**, then say “Hey Pakize.” The GUI displays the listening state, signal-energy level, confidence feedback, and accepted detections.

## Run Real-Time Terminal Inference

```bash
python realtime_inference.py
```

Stop listening with `Ctrl+C`.

## Predict an Audio File

```bash
python predict_audio.py path/to/audio.wav
```

Machine-readable JSON output:

```bash
python predict_audio.py path/to/audio.wav --json
```

Override the saved decision threshold:

```bash
python predict_audio.py path/to/audio.wav --threshold 0.90
```

Example output:

```json
{
  "audio_path": "/absolute/path/to/audio.wav",
  "wake_phrase": "Hey Pakize",
  "probability": 0.96,
  "threshold": 0.92,
  "detected": true
}
```

## Rebuild the Dataset

The dataset builder converts recordings into fixed-size acoustic feature vectors:

```bash
python build_dataset.py
```

The generated `dataset.csv` contains aggregated MFCC, delta, delta-delta, zero-crossing-rate, RMS, and spectral-centroid features.

## Train the Models

Compare the general wake-word models:

```bash
python train_model.py
```

Train and calibrate the exact-phrase classifier:

```bash
python train_exact_phrase_model.py
```

The training pipeline uses stratified splits, class balancing, GridSearchCV, F1 scoring, confusion matrices, and saved model summaries.

## Saved Evaluation Results

The included exact-phrase evaluation summary reports:

| Metric | Value |
| --- | ---: |
| Accuracy | 95.28% |
| Positive-class precision | 34.62% |
| Positive-class recall | 30.00% |
| Positive-class F1 | 32.14% |
| Calibrated threshold | 0.920 |

The dataset is strongly imbalanced, so overall accuracy alone is not a reliable measure of wake-word quality. Positive-class precision, recall, F1, false activations in continuous listening, and performance on unseen speakers are more meaningful. The current model should therefore be treated as an experimental baseline rather than a production-ready detector.

## Design Notes

- Audio is resampled to 16 kHz mono.
- Inputs are normalized and fitted to a one-second analysis window.
- Real-time inference uses pre-roll buffering, silence-based utterance finalization, energy checks, zero-crossing-rate filtering, and a cooldown period.
- Hard negatives include similar “Hey …” phrases to reduce accidental activation.
- `WakeWordInferenceService` keeps model loading separate from the CLI and makes file inference reusable.
- Paths are resolved relative to the repository, so commands work even when launched from another directory.

## Future Improvements

- Speaker-independent cross-validation and a larger balanced dataset.
- Precision-recall and ROC curve reporting.
- False-accepts-per-hour testing on long background recordings.
- CNN, CRNN, or tiny transformer baselines using log-Mel spectrograms.
- ONNX or TensorFlow Lite export for mobile and edge deployment.
- Configurable wake phrase and multilingual training support.

## License

Released under the [MIT License](LICENSE).
