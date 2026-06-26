import os
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")   # GUI olmayan ortam için
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, ConfusionMatrixDisplay
)
from train_exact_phrase_model import train_exact_phrase_model

DATASET_CSV = "dataset.csv"
MODEL_DIR   = "models"
MODEL_PATH  = os.path.join(MODEL_DIR, "wakeword_model.joblib")

# ─── Veri Temizleme ──────────────────────────────────────────────────────────

def clean_dataset(df):
    """Sıfır-feature satırları temizle (bozuk / sessiz dosyalar)"""
    feature_cols = [c for c in df.columns if c.startswith("MFCC_")]
    mask = df[feature_cols].abs().sum(axis=1) > 1e-6
    removed = len(df) - mask.sum()
    if removed > 0:
        print(f"[Temizlik] {removed} bozuk/sessiz satır kaldırıldı.")
    return df[mask].reset_index(drop=True)


# ─── Model Tanımları + Grid Search ───────────────────────────────────────────

def build_and_tune_models(X_train, y_train):
    """
    Her model için GridSearchCV ile en iyi parametreleri bul.
    Döndürür: {isim: (en_iyi_pipeline, en_iyi_params, cv_f1_ortalama)}
    """
    candidates = {}

    # ── 1. LinearSVC ──────────────────────────────────────────────────────────
    print("\n--- GridSearch: LinearSVC ---")
    base_svc = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LinearSVC(class_weight="balanced", random_state=42, max_iter=20000))
    ])
    grid_svc = GridSearchCV(
        base_svc,
        param_grid={"clf__C": [0.01, 0.1, 1.0, 5.0, 10.0]},
        cv=5, scoring="f1", n_jobs=-1, verbose=0
    )
    grid_svc.fit(X_train.values, y_train.values)
    print(f"  En iyi C = {grid_svc.best_params_['clf__C']:.4g}  |  CV F1 = {grid_svc.best_score_:.4f}")
    candidates["LinearSVC"] = (grid_svc.best_estimator_, grid_svc.best_params_, grid_svc.best_score_)

    # ── 2. LogisticRegression ─────────────────────────────────────────────────
    print("\n--- GridSearch: LogisticRegression ---")
    base_lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(class_weight="balanced", random_state=42, max_iter=5000))
    ])
    grid_lr = GridSearchCV(
        base_lr,
        param_grid={"clf__C": [0.01, 0.1, 1.0, 5.0, 10.0]},
        cv=5, scoring="f1", n_jobs=-1, verbose=0
    )
    grid_lr.fit(X_train.values, y_train.values)
    print(f"  En iyi C = {grid_lr.best_params_['clf__C']:.4g}  |  CV F1 = {grid_lr.best_score_:.4f}")
    candidates["LogisticRegression"] = (grid_lr.best_estimator_, grid_lr.best_params_, grid_lr.best_score_)

    # ── 3. RandomForest ───────────────────────────────────────────────────────
    print("\n--- GridSearch: RandomForest ---")
    base_rf = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1))
    ])
    grid_rf = GridSearchCV(
        base_rf,
        param_grid={
            "clf__n_estimators": [100, 200, 400],
            "clf__max_depth":    [10, 20, None],
        },
        cv=5, scoring="f1", n_jobs=-1, verbose=0
    )
    grid_rf.fit(X_train.values, y_train.values)
    print(f"  En iyi params = {grid_rf.best_params_}  |  CV F1 = {grid_rf.best_score_:.4f}")
    candidates["RandomForest"] = (grid_rf.best_estimator_, grid_rf.best_params_, grid_rf.best_score_)

    return candidates


# ─── Confusion Matrix Görselleştirme ─────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, model_name, save_path):
    """Seaborn heatmap ile confusion matrix çizer ve kaydeder."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")

    labels = ["Negatif (0)", "Pozitif / Hey Pakize (1)"]

    # Ham sayılar
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        ax=axes[0], linewidths=0.5
    )
    axes[0].set_title("Ham Sayılar")
    axes[0].set_xlabel("Tahmin")
    axes[0].set_ylabel("Gerçek")

    # Normalize (yüzde)
    sns.heatmap(
        cm_norm, annot=True, fmt=".1%", cmap="YlOrRd",
        xticklabels=labels, yticklabels=labels,
        ax=axes[1], linewidths=0.5
    )
    axes[1].set_title("Normalize (Yüzde)")
    axes[1].set_xlabel("Tahmin")
    axes[1].set_ylabel("Gerçek")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [CM] Kaydedildi → {save_path}")


# ─── t-SNE Görselleştirme ────────────────────────────────────────────────────

def plot_tsne(X, y, save_path="tsne_visualization.png"):
    """MFCC özelliklerini t-SNE ile 2 boyuta düşürüp kaydeder."""
    print("\nt-SNE görselleştirmesi oluşturuluyor...")
    try:
        # Çok büyük veri setleri için alt örnekleme
        MAX_POINTS = 3000
        if len(X) > MAX_POINTS:
            np.random.seed(42)
            idx = np.random.choice(len(X), MAX_POINTS, replace=False)
            X_s = X[idx]
            y_s = y[idx]
            print(f"  Alt örnekleme: {len(X)} → {MAX_POINTS} nokta")
        else:
            X_s, y_s = X, y

        tsne = TSNE(n_components=2, perplexity=30, n_iter=1000,
                    random_state=42, learning_rate="auto", init="pca")
        X_2d = tsne.fit_transform(X_s)

        fig, ax = plt.subplots(figsize=(11, 8))
        colors = {0: "#4C72B0", 1: "#DD4444"}
        names  = {0: "Negatif (Diğer Sesler)", 1: "Pozitif — Hey Pakize"}

        for label in [0, 1]:
            mask = (y_s == label)
            ax.scatter(
                X_2d[mask, 0], X_2d[mask, 1],
                c=colors[label], label=names[label],
                alpha=0.65, s=22, edgecolors="none"
            )

        ax.set_title("MFCC Özelliklerinin t-SNE ile 2D Gösterimi", fontsize=15, fontweight="bold")
        ax.set_xlabel("t-SNE Boyut 1", fontsize=12)
        ax.set_ylabel("t-SNE Boyut 2", fontsize=12)
        ax.legend(fontsize=12, markerscale=2)
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()

        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  [t-SNE] Kaydedildi → {save_path}")
    except Exception as e:
        print(f"  [t-SNE] Hata: {e}")


# ─── Ana Fonksiyon ───────────────────────────────────────────────────────────

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    # ── Veri yükleme ──────────────────────────────────────────────────────────
    df = pd.read_csv(DATASET_CSV)
    print(f"Orijinal dataset: {df.shape}")
    df = clean_dataset(df)

    X = df.drop(columns=["Dosya Adı", "Etiket (Label)"])
    y = df["Etiket (Label)"]

    print(f"Temizlenmiş dataset: {X.shape}")
    print(f"Pozitif: {(y == 1).sum()}, Negatif: {(y == 0).sum()}")

    # ── t-SNE (tüm veri üzerinde) ─────────────────────────────────────────────
    plot_tsne(X.values, y.values)

    # ── Train / Val / Test bölüşümü ───────────────────────────────────────────
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )
    print(f"\nTrain: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    print(f"Feature count: {X.shape[1]}")

    # ── GridSearch + Model Karşılaştırması ────────────────────────────────────
    print("\n" + "=" * 65)
    print("GRIDSERACH + MODEL KARŞILAŞTIRMASI")
    print("=" * 65)

    tuned_models = build_and_tune_models(X_train, y_train)

    best_model    = None
    best_name     = None
    best_val_f1   = -1.0

    results_table = []

    for name, (model, best_params, cv_f1) in tuned_models.items():
        print(f"\n{'─'*55}")
        print(f"MODEL: {name}  |  En iyi params: {best_params}")

        # Validation
        val_pred  = model.predict(X_val.values)
        val_f1    = f1_score(y_val, val_pred)
        val_acc   = accuracy_score(y_val, val_pred)

        # Test
        test_pred = model.predict(X_test.values)
        test_f1   = f1_score(y_test, test_pred)
        test_acc  = accuracy_score(y_test, test_pred)

        print(f"  CV F1     : {cv_f1:.4f}")
        print(f"  Val  Acc  : {val_acc:.4f}  |  Val F1  : {val_f1:.4f}")
        print(f"  Test Acc  : {test_acc:.4f}  |  Test F1 : {test_f1:.4f}")
        print(classification_report(y_test, test_pred, digits=4,
                                    target_names=["Negatif", "Hey Pakize"]))

        # Confusion matrix her model için kaydet
        cm_path = os.path.join(MODEL_DIR, f"confusion_matrix_{name}.png")
        plot_confusion_matrix(y_test, test_pred, name, cm_path)

        results_table.append({
            "Model": name, "Best Params": str(best_params),
            "CV F1": round(cv_f1, 4),
            "Val F1": round(val_f1, 4), "Val Acc": round(val_acc, 4),
            "Test F1": round(test_f1, 4), "Test Acc": round(test_acc, 4),
        })

        # En iyi modeli Val F1'e göre seç
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_name   = name
            best_model  = model
            best_test_pred = test_pred

    # ── Sonuç tablosu ─────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("SONUÇ TABLOSU")
    print("=" * 65)
    res_df = pd.DataFrame(results_table)
    print(res_df.to_string(index=False))

    # ── En iyi model ──────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print(f"✓ EN İYİ MODEL: {best_name}  (Val F1: {best_val_f1:.4f})")
    print("=" * 65)

    # En iyi modelin confusion matrix'ini ayrıca BEST olarak kaydet
    best_cm_path = os.path.join(MODEL_DIR, "confusion_matrix_BEST.png")
    plot_confusion_matrix(y_test, best_test_pred, f"BEST — {best_name}", best_cm_path)

    # Modeli kaydet
    joblib.dump(best_model, MODEL_PATH)
    print(f"Model kaydedildi: {MODEL_PATH}")

    # Özet bilgisini kaydet
    summary_path = os.path.join(MODEL_DIR, "training_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"En İyi Model: {best_name}\n")
        f.write(f"Val F1: {best_val_f1:.4f}\n\n")
        f.write(res_df.to_string(index=False))
    print(f"Özet kaydedildi: {summary_path}")
    train_exact_phrase_model()

    print("\n[Eğitim tamamlandı]")
    print("  tsne_visualization.png")
    print(f"  models/confusion_matrix_BEST.png   ← {best_name}")
    print("  models/wakeword_model.joblib")


if __name__ == "__main__":
    main()
