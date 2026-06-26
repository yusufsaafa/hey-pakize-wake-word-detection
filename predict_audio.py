from __future__ import annotations

import argparse
import json
from pathlib import Path

from exact_phrase import DEFAULT_MODEL_PATH
from inference_service import WakeWordInferenceService


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Hey Pakize wake-word inference on one audio file.")
    parser.add_argument("audio_path", type=Path, help="Path to a WAV/MP3/FLAC audio file.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Exact-phrase model bundle.")
    parser.add_argument("--threshold", type=float, default=None, help="Override the model decision threshold.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    service = WakeWordInferenceService(args.model, threshold=args.threshold)
    result = service.predict_file(args.audio_path)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return

    verdict = "DETECTED" if result.detected else "NOT DETECTED"
    print(f"Wake phrase: {result.wake_phrase}")
    print(f"Result: {verdict}")
    print(f"Probability: {result.probability:.4f}")
    print(f"Threshold: {result.threshold:.4f}")


if __name__ == "__main__":
    main()
