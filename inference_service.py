from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa

from exact_phrase import (
    DEFAULT_MODEL_PATH,
    SR,
    load_exact_phrase_bundle,
    predict_exact_phrase_probability,
)
from project_paths import resolve_path


@dataclass(frozen=True)
class PredictionResult:
    audio_path: str
    probability: float
    threshold: float
    detected: bool
    wake_phrase: str = "Hey Pakize"

    def to_dict(self) -> dict[str, str | float | bool]:
        return {
            "audio_path": self.audio_path,
            "wake_phrase": self.wake_phrase,
            "probability": self.probability,
            "threshold": self.threshold,
            "detected": self.detected,
        }


class WakeWordInferenceService:
    """Load the exact-phrase model once and reuse it for audio inference."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, threshold: float | None = None) -> None:
        self.model_path = resolve_path(model_path)
        self.bundle = load_exact_phrase_bundle(self.model_path)
        self.threshold = float(threshold if threshold is not None else self.bundle.get("threshold", 0.80))

    def predict_file(self, audio_path: str | Path) -> PredictionResult:
        path = resolve_path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")

        audio, _ = librosa.load(path, sr=SR, mono=True)
        probability = predict_exact_phrase_probability(self.bundle, audio)
        return PredictionResult(
            audio_path=str(path),
            probability=probability,
            threshold=self.threshold,
            detected=probability >= self.threshold,
        )
