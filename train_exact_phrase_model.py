from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from exact_phrase import (
    DEFAULT_MODEL_PATH,
    featurize_file,
    list_exact_negative_files,
    list_exact_positive_files,
)

DEFAULT_SUMMARY_PATH = "models/exact_phrase_summary.txt"
CONFUSABLE_TOKENS = ("hey", "pakize", "pakiz", "paki", "salih")
EXCLUDED_EXACT_KEYWORDS = ("alpha_cisse",)


def build_model():
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=5000,
                    C=1.0,
                    random_state=42,
                ),
            ),
        ]
    )


def collect_examples():
    positive_files = [
        path
        for path in list_exact_positive_files()
        if not any(token in path.name.lower() for token in EXCLUDED_EXACT_KEYWORDS)
    ]
    negative_files = [
        path
        for path in list_exact_negative_files()
        if not any(token in path.name.lower() for token in EXCLUDED_EXACT_KEYWORDS)
    ]

    if not positive_files:
        raise RuntimeError("No exact-phrase positive files were found in data/positive.")
    if not negative_files:
        raise RuntimeError("No exact-phrase negative files were found.")

    features = []
    labels = []
    names = []

    for label, files in ((1, positive_files), (0, negative_files)):
        for path in files:
            try:
                features.append(featurize_file(path))
                labels.append(label)
                names.append(path.name)
            except Exception as exc:
                print(f"[Exact] Skipping {path}: {exc}")

    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        names,
        positive_files,
        negative_files,
    )


def pick_threshold(model, positive_files, negative_files):
    positive_scores = np.array(
        [float(model.predict_proba([featurize_file(path)])[0, 1]) for path in positive_files],
        dtype=np.float32,
    )

    confusable_files = [
        path
        for path in negative_files
        if any(token in path.name.lower() for token in CONFUSABLE_TOKENS)
    ]
    confusable_scores = np.array(
        [float(model.predict_proba([featurize_file(path)])[0, 1]) for path in confusable_files],
        dtype=np.float32,
    )

    threshold = 0.92
    if confusable_scores.size:
        threshold = max(threshold, float(np.percentile(confusable_scores, 99.5)) + 0.10)
    threshold = round(max(0.55, threshold), 3)

    return threshold, positive_scores, confusable_scores


def write_summary(
    summary_path,
    eval_report,
    eval_confusion,
    threshold,
    positive_scores,
    confusable_scores,
    positive_count,
    negative_count,
):
    lines = [
        "Exact Phrase Model Summary",
        f"Positive files: {positive_count}",
        f"Negative files: {negative_count}",
        f"Threshold: {threshold:.3f}",
        "",
        "Evaluation confusion matrix:",
        str(eval_confusion),
        "",
        "Evaluation report:",
        eval_report,
        "",
        "Training-set score diagnostics:",
        f"Min positive probability: {float(np.min(positive_scores)):.4f}",
        f"Median positive probability: {float(np.median(positive_scores)):.4f}",
    ]

    if confusable_scores.size:
        lines.extend(
            [
                f"Max confusable negative probability: {float(np.max(confusable_scores)):.4f}",
                f"99th percentile confusable probability: {float(np.percentile(confusable_scores, 99)):.4f}",
            ]
        )
    else:
        lines.append("No confusable negative files were found.")

    Path(summary_path).write_text("\n".join(lines), encoding="utf-8")


def train_exact_phrase_model(
    model_path=DEFAULT_MODEL_PATH,
    summary_path=DEFAULT_SUMMARY_PATH,
):
    X, y, _, positive_files, negative_files = collect_examples()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    eval_model = build_model()
    eval_model.fit(X_train, y_train)
    y_pred = eval_model.predict(X_test)

    eval_confusion = confusion_matrix(y_test, y_pred)
    eval_report = classification_report(y_test, y_pred, digits=4)

    final_model = build_model()
    final_model.fit(X, y)

    threshold, positive_scores, confusable_scores = pick_threshold(
        final_model,
        positive_files,
        negative_files,
    )

    bundle = {
        "model": final_model,
        "threshold": threshold,
        "positive_count": len(positive_files),
        "negative_count": len(negative_files),
        "feature_dim": int(X.shape[1]),
    }
    joblib.dump(bundle, model_path)

    write_summary(
        summary_path=summary_path,
        eval_report=eval_report,
        eval_confusion=eval_confusion,
        threshold=threshold,
        positive_scores=positive_scores,
        confusable_scores=confusable_scores,
        positive_count=len(positive_files),
        negative_count=len(negative_files),
    )

    print("[Exact] Model saved:", model_path)
    print("[Exact] Summary saved:", summary_path)
    print("[Exact] Threshold:", f"{threshold:.3f}")
    if confusable_scores.size:
        print(
            "[Exact] Max confusable negative probability:",
            f"{float(np.max(confusable_scores)):.4f}",
        )
    print("[Exact] Min positive probability:", f"{float(np.min(positive_scores)):.4f}")

    return bundle


def main():
    train_exact_phrase_model()


if __name__ == "__main__":
    main()
