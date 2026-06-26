import os
import glob
import numpy as np
import pandas as pd
import librosa

SR = 16000
DURATION = 1.0
TARGET_LEN = int(SR * DURATION)
N_MFCC = 20

POS_DIRS = ["data/positive"]
NEG_DIRS = ["data/negative", "data_aug/negative"]

OUT_CSV = "dataset.csv"


def load_and_fix_length(path, sr=SR, target_len=TARGET_LEN):
    y, _ = librosa.load(path, sr=sr, mono=True)

    if y is None or len(y) == 0:
        raise ValueError("Ses verisi boş veya okunamadı.")

    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    y = librosa.util.normalize(y)
    return y


def extract_features(y, sr=SR, n_mfcc=N_MFCC):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)

    feat_parts = []

    for block in [mfcc, delta, delta2]:
        feat_parts.append(np.mean(block, axis=1))
        feat_parts.append(np.std(block, axis=1))

    for block in [zcr, rms, centroid]:
        feat_parts.append(np.mean(block, axis=1))
        feat_parts.append(np.std(block, axis=1))

    features = np.concatenate(feat_parts).astype(np.float32)
    return features


def collect_files(folders):
    files = []
    for folder in folders:
        if os.path.exists(folder):
            files.extend(glob.glob(os.path.join(folder, "*.wav")))
    return sorted(files)


def main():
    rows = []

    pos_files = collect_files(POS_DIRS)
    neg_files = collect_files(NEG_DIRS)

    print("Pozitif dosya sayısı:", len(pos_files))
    print("Negatif dosya sayısı:", len(neg_files))

    skipped = 0
    for path in pos_files:
        try:
            y = load_and_fix_length(path)
            feats = extract_features(y)

            # Sessiz/bozuk dosya kontrolü: tüm feature'lar sıfırsa atla
            if np.all(np.abs(feats[1:]) < 1e-6):
                print(f"[UYARI] Sessiz/bozuk dosya atlandı: {path}")
                skipped += 1
                continue

            row = {
                "Dosya Adı": os.path.basename(path),
                **{f"MFCC_{i+1}": float(v) for i, v in enumerate(feats)},
                "Etiket (Label)": 1
            }
            rows.append(row)
        except Exception as e:
            print(f"[HATA] {path}: {repr(e)}")

    for path in neg_files:
        try:
            y = load_and_fix_length(path)
            feats = extract_features(y)

            # Sessiz/bozuk dosya kontrolü
            if np.all(np.abs(feats[1:]) < 1e-6):
                print(f"[UYARI] Sessiz/bozuk dosya atlandı: {path}")
                skipped += 1
                continue

            row = {
                "Dosya Adı": os.path.basename(path),
                **{f"MFCC_{i+1}": float(v) for i, v in enumerate(feats)},
                "Etiket (Label)": 0
            }
            rows.append(row)
        except Exception as e:
            print(f"[HATA] {path}: {repr(e)}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    print(f"\nDataset kaydedildi: {OUT_CSV}")
    print("Shape:", df.shape)
    print(f"Atlanan bozuk/sessiz dosya sayısı: {skipped}")
    print("\nSınıf dağılımı:")
    print(df["Etiket (Label)"].value_counts())
    pos_count = len(df[df["Etiket (Label)"] == 1])
    neg_count = len(df[df["Etiket (Label)"] == 0])
    if pos_count > 0:
        print(f"Negatif/Pozitif oranı: {neg_count/pos_count:.2f}:1")


if __name__ == "__main__":
    main()