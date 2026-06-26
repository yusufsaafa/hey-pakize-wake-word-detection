from pathlib import Path

from project_paths import DATA_DIR, AUGMENTED_DATA_DIR, MODELS_DIR

import joblib
import librosa
import numpy as np

SR = 16000
TARGET_LEN = SR
N_MFCC = 20
FIXED_FRAMES = 32
DEFAULT_MODEL_PATH = MODELS_DIR / "exact_phrase_model.joblib"


def fit_or_pad(y, target_len=TARGET_LEN):
    if len(y) < target_len:
        return np.pad(y, (0, target_len - len(y)))
    return y[:target_len]


def resize_feature_frames(arr, target_frames=FIXED_FRAMES):
    src_frames = arr.shape[1]
    if src_frames == target_frames:
        return arr.astype(np.float32)

    src_idx = np.linspace(0.0, 1.0, src_frames)
    dst_idx = np.linspace(0.0, 1.0, target_frames)
    resized = np.empty((arr.shape[0], target_frames), dtype=np.float32)

    for i in range(arr.shape[0]):
        resized[i] = np.interp(dst_idx, src_idx, arr[i]).astype(np.float32)

    return resized


def extract_temporal_features(
    y,
    sr=SR,
    target_len=TARGET_LEN,
    n_mfcc=N_MFCC,
    fixed_frames=FIXED_FRAMES,
):
    y = fit_or_pad(y, target_len=target_len)
    y = librosa.util.normalize(y).astype(np.float32)

    mfcc = resize_feature_frames(
        librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc),
        target_frames=fixed_frames,
    )
    delta = resize_feature_frames(
        librosa.feature.delta(mfcc),
        target_frames=fixed_frames,
    )
    delta2 = resize_feature_frames(
        librosa.feature.delta(mfcc, order=2),
        target_frames=fixed_frames,
    )
    zcr = resize_feature_frames(
        librosa.feature.zero_crossing_rate(y),
        target_frames=fixed_frames,
    )
    rms = resize_feature_frames(
        librosa.feature.rms(y=y),
        target_frames=fixed_frames,
    )
    centroid = resize_feature_frames(
        librosa.feature.spectral_centroid(y=y, sr=sr),
        target_frames=fixed_frames,
    )

    stacked = np.vstack([mfcc, delta, delta2, zcr, rms, centroid]).astype(np.float32)
    return stacked.flatten().reshape(1, -1)


def featurize_file(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    return extract_temporal_features(y)[0]


def list_exact_positive_files():
    base_dir = DATA_DIR / "positive"
    if not base_dir.exists():
        return []
    return sorted(p for p in base_dir.glob("*.wav") if "wake" in p.name.lower())


def list_exact_negative_files():
    files = []
    for folder in [DATA_DIR / "negative", AUGMENTED_DATA_DIR / "negative"]:
        if folder.exists():
            files.extend(sorted(folder.glob("*.wav")))

    positive_dir = DATA_DIR / "positive"
    if positive_dir.exists():
        files.extend(
            sorted(p for p in positive_dir.glob("*.wav") if "wake" not in p.name.lower())
        )

    unique_paths = {}
    for path in files:
        unique_paths[str(path)] = path
    return list(unique_paths.values())


def load_exact_phrase_bundle(model_path=DEFAULT_MODEL_PATH):
    bundle = joblib.load(model_path)
    if isinstance(bundle, dict) and "model" in bundle:
        bundle.setdefault("threshold", 0.80)
        return bundle
    return {"model": bundle, "threshold": 0.80}


def predict_exact_phrase_probability(bundle, y):
    model = bundle["model"]
    feats = extract_temporal_features(y)

    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(feats)[0, 1])

    if hasattr(model, "decision_function"):
        raw_score = float(model.decision_function(feats)[0])
        return float(1.0 / (1.0 + np.exp(-raw_score)))

    return float(model.predict(feats)[0])
