import os
import glob
import random
import numpy as np
import soundfile as sf
import librosa

SR = 16000
TARGET_LEN = 16000  # 1 saniye

INPUT_POS = "data/positive"
INPUT_NEG = "data/negative"

OUT_POS = "data_aug/positive"
OUT_NEG = "data_aug/negative"

AUGS_PER_FILE_POS = 15   # ↑ artırıldı (önceki: 10)
AUGS_PER_FILE_NEG = 4


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def fix_length(y, target_len=TARGET_LEN):
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]
    return y


def load_audio(path, sr=SR):
    y, _ = librosa.load(path, sr=sr, mono=True)
    y = fix_length(y)
    y = librosa.util.normalize(y)
    return y


def add_white_noise(y, noise_level=0.02):
    noise = np.random.randn(len(y)).astype(np.float32)
    return y + noise_level * noise


def add_pink_noise(y, noise_level=0.02):
    """1/f (pembe) gürültü — doğal ortam sesine daha yakın."""
    n = len(y)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = 1e-6  # DC'yi sıfırdan koru
    power = 1.0 / np.sqrt(freqs)
    sr_noise = np.random.randn(n // 2 + 1) + 1j * np.random.randn(n // 2 + 1)
    pink = np.fft.irfft(power * sr_noise, n=n).astype(np.float32)
    pink = pink / (np.max(np.abs(pink)) + 1e-9)
    return y + noise_level * pink


def apply_room_reverb(y, sr=SR, room_scale=0.3):
    """Basit çok dokunuşlu gecikme ile oda yankısı simülasyonu."""
    delays_ms = [12, 25, 40, 60]
    decays    = [0.35, 0.22, 0.14, 0.08]
    reverb = y.copy()
    for d_ms, decay in zip(delays_ms, decays):
        d_samples = int(sr * d_ms / 1000.0 * room_scale)
        if d_samples < 1:
            continue
        shifted = np.zeros_like(y)
        if d_samples < len(y):
            shifted[d_samples:] = y[:-d_samples]
        reverb = reverb + decay * shifted
    return reverb


def change_gain(y, gain=1.0):
    return y * gain


def time_shift(y, shift_samples):
    return np.roll(y, shift_samples)


def pitch_shift(y, sr=SR, n_steps=0.5):
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)


def time_stretch_and_fix(y, rate=1.0):
    stretched = librosa.effects.time_stretch(y, rate=rate)
    stretched = fix_length(stretched)
    return stretched


def mix_background(y, bg, snr_scale=0.08):
    bg = fix_length(bg, len(y))
    bg = librosa.util.normalize(bg)
    mixed = y + snr_scale * bg
    return mixed


def safe_audio(y):
    y = np.nan_to_num(y)
    max_abs = np.max(np.abs(y)) + 1e-9
    if max_abs > 1.0:
        y = y / max_abs
    return y.astype(np.float32)


def save_audio(path, y, sr=SR):
    y = safe_audio(y)
    sf.write(path, y, sr, subtype="PCM_16")


def collect_wavs(folder):
    return sorted(glob.glob(os.path.join(folder, "*.wav")))


def random_augment(y, sr=SR, background_pool=None, is_positive=True):
    y_aug = y.copy()

    # 1) Gain
    gain = random.uniform(0.85, 1.15) if is_positive else random.uniform(0.80, 1.20)
    y_aug = change_gain(y_aug, gain)

    # 2) Zaman kaydırma
    shift_ms = random.uniform(-100, 100) if is_positive else random.uniform(-150, 150)
    shift_samples = int(sr * shift_ms / 1000.0)
    y_aug = time_shift(y_aug, shift_samples)

    # 3) Gürültü — beyaz veya pembe, rastgele seç
    if random.random() < 0.85:
        noise_level = random.uniform(0.015, 0.06) if is_positive else random.uniform(0.02, 0.07)
        if random.random() < 0.5:
            y_aug = add_white_noise(y_aug, noise_level)
        else:
            y_aug = add_pink_noise(y_aug, noise_level)

    # 4) Pitch shift — ±3 yarım ton (ince/kalın ses simülasyonu)
    if random.random() < 0.70:
        n_steps = random.uniform(-3.0, 3.0) if is_positive else random.uniform(-2.0, 2.0)
        y_aug = pitch_shift(y_aug, sr=sr, n_steps=n_steps)

    # 5) Hız değişimi — %85–115
    if random.random() < 0.65:
        rate = random.uniform(0.85, 1.15) if is_positive else random.uniform(0.88, 1.12)
        y_aug = time_stretch_and_fix(y_aug, rate)

    # 6) Oda yankısı (reverb) — sadece pozitifler için
    if is_positive and random.random() < 0.40:
        room_scale = random.uniform(0.15, 0.55)
        y_aug = apply_room_reverb(y_aug, sr=sr, room_scale=room_scale)

    # 7) Arka plan ses karıştırma
    if background_pool and random.random() < 0.5:
        bg_path = random.choice(background_pool)
        bg, _ = librosa.load(bg_path, sr=sr, mono=True)
        y_aug = mix_background(y_aug, bg, snr_scale=random.uniform(0.03, 0.10))

    y_aug = fix_length(y_aug)
    y_aug = safe_audio(y_aug)
    return y_aug


def augment_folder(input_folder, output_folder, aug_count, background_pool=None, is_positive=True):
    ensure_dir(output_folder)
    wavs = collect_wavs(input_folder)

    total = len(wavs)
    for idx, wav_path in enumerate(wavs, 1):
        base = os.path.splitext(os.path.basename(wav_path))[0]

        try:
            y = load_audio(wav_path)

            # orijinali de kopyala
            save_audio(os.path.join(output_folder, f"{base}_orig.wav"), y)

            for i in range(aug_count):
                y_aug = random_augment(
                    y,
                    background_pool=background_pool,
                    is_positive=is_positive
                )
                save_audio(os.path.join(output_folder, f"{base}_aug_{i+1}.wav"), y_aug)

            print(f"[{idx}/{total}] OK: {os.path.basename(wav_path)}")

        except Exception as e:
            print(f"[HATA] {wav_path}: {repr(e)}")


def main():
    # İstersen buraya gürültü/müzik klasörü ekle
    noise_backgrounds = collect_wavs("data/background") if os.path.exists("data/background") else []

    print(f"=== POZİTİF AUGMENTATION ({AUGS_PER_FILE_POS} aug/dosya) ===")
    augment_folder(
        INPUT_POS,
        OUT_POS,
        aug_count=AUGS_PER_FILE_POS,
        background_pool=noise_backgrounds,
        is_positive=True
    )

    print(f"\n=== NEGATİF AUGMENTATION ({AUGS_PER_FILE_NEG} aug/dosya) ===")
    augment_folder(
        INPUT_NEG,
        OUT_NEG,
        aug_count=AUGS_PER_FILE_NEG,
        background_pool=noise_backgrounds,
        is_positive=False
    )

    print("\nAugmentation tamamlandı.")
    pos_count = len(collect_wavs(OUT_POS))
    neg_count = len(collect_wavs(OUT_NEG))
    print(f"data_aug/positive: {pos_count} dosya")
    print(f"data_aug/negative: {neg_count} dosya")


if __name__ == "__main__":
    main()