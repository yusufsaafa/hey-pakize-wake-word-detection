"""
generate_hard_negatives.py
==========================
"Hey Pakize" sisteminin false positive vermesine yol açan sesler için
zor negatif (hard negative) örnekler üretir.

Kategoriler:
1. TTS ile Türkçe benzer sesler (hey, pakize, hayır, merhaba, ...)
2. Programatik alkış sesi (impulsive noise bursts)
3. Beyaz gürültü / ortam sesi varyasyonları
4. Gürültülü arka plan konuşması simülasyonu

Gereksinimler:
  pip install pyttsx3 soundfile librosa numpy
  (gTTS opsiyonel, pyttsx3 yoksa fallback)
"""

import os
import time
import random
import numpy as np
import soundfile as sf
import librosa

# ─── Konfigürasyon ───────────────────────────────────────────────────────────
SR = 16000
TARGET_LEN = 16000          # 1 sn @ 16kHz
OUT_DIR = "data/negative"
os.makedirs(OUT_DIR, exist_ok=True)

# TTS backend seçimi
try:
    from gtts import gTTS
    TTS_BACKEND = "gTTS"
    print("[TTS] gTTS yüklendi.")
except Exception:
    TTS_BACKEND = None
    print("[TTS] gTTS bulunamadı, programatik sesler kullanılacak.")


# ─── Yardımcı Fonksiyonlar ───────────────────────────────────────────────────

def fix_length(y, target=TARGET_LEN):
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)))
    else:
        y = y[:target]
    return y.astype(np.float32)


def safe_write(path, y, sr=SR):
    y = np.nan_to_num(y)
    peak = np.max(np.abs(y)) + 1e-9
    if peak > 1.0:
        y = y / peak
    y = fix_length(y)
    sf.write(path, y, sr, subtype="PCM_16")


def add_noise(y, level=0.02):
    return y + level * np.random.randn(len(y)).astype(np.float32)


def apply_gain(y, gain):
    return np.clip(y * gain, -1.0, 1.0)


def time_shift(y, ms):
    samples = int(SR * ms / 1000.0)
    return np.roll(y, samples)


def pitch_shift_safe(y, n_steps):
    try:
        return librosa.effects.pitch_shift(y, sr=SR, n_steps=n_steps)
    except Exception:
        return y


def speed_change(y, rate):
    try:
        stretched = librosa.effects.time_stretch(y, rate=rate)
        return fix_length(stretched)
    except Exception:
        return y


# ─── 1) TTS Üretimi ──────────────────────────────────────────────────────────

# "Hey Pakize"ye çok benzeyen ama farklı olan 38 Türkçe söz/cümle
TTS_PHRASES = [
    # Tek kelimeler
    "hey",
    "Pakize",
    "merhaba",
    "evet",
    "hayır",
    "tamam",
    "dur",
    # Hey + benzer Türkçe isimler (false positive kaynakları)
    "hey Salih",
    "hey Mustafa",
    "hey Ali",
    "hey Ayşe",
    "hey Fatma",
    "hey Mehmet",
    "hey Zeynep",
    "hey Ahmet",
    "hey Emre",
    "hey Burak",
    "hey Yusuf",
    "hey Hasan",
    "hey Hüseyin",
    "hey Kemal",
    "hey Murat",
    "hey Özlem",
    # Kısmi / benzer sesler
    "hey Paki",
    "hey Pakiz",
    "hey hey hey",
    "Pakize gel",
    "Pakize dur",
    # Diğer uyandırma sözcükleri (cross-wake-word karışıklığı)
    "hey Siri",
    "hey Google",
    "Alexa",
    "merhaba Pakize",
    "selam Pakize",
]


def generate_tts_samples():
    """gTTS ile TTS sesleri üretir, her ifade için varyasyon kaydeder."""
    if len(TTS_PHRASES) == 0:
        return 0
    if TTS_BACKEND != "gTTS":
        print("[TTS] gTTS yok, TTS adımı atlanıyor.")
        return 0

    from gtts import gTTS
    count = 0
    tmp_mp3 = os.path.join(OUT_DIR, "_tts_tmp.mp3")

    for phrase in TTS_PHRASES:
        for slow in [False, True]:
            try:
                tts = gTTS(text=phrase, lang='tr', slow=slow)
                tts.save(tmp_mp3)

                y, _ = librosa.load(tmp_mp3, sr=SR, mono=True)
                if len(y) == 0:
                    continue

                safe_name = phrase.replace(" ", "_").replace("ş", "s").replace("ğ", "g") \
                    .replace("ü", "u").replace("ö", "o").replace("ı", "i").replace("ç", "c")
                
                speed_str = "slow" if slow else "fast"
                base_name = f"tts_{safe_name}_{speed_str}"

                # Orijinal
                out_path = os.path.join(OUT_DIR, f"{base_name}.wav")
                safe_write(out_path, y)
                count += 1

                # Gürültülü
                y_noisy = add_noise(y, level=random.uniform(0.02, 0.05))
                safe_write(os.path.join(OUT_DIR, f"{base_name}_noisy.wav"), y_noisy)
                count += 1

            except Exception as e:
                print(f"  [!] TTS hatası '{phrase}': {e}")

    if os.path.exists(tmp_mp3):
        os.remove(tmp_mp3)

    print(f"[TTS] {count} TTS dosyası oluşturuldu.")
    return count


# ─── 2) Programatik Alkış Sesi ───────────────────────────────────────────────

def make_clap(duration_ms=60, sr=SR):
    """
    Gerçekçi alkış sesi: yüksek frekanslı impulsive burst + hızlı decay.
    ZCR çok yüksek, RMS patlamalar halinde — VAD bunu konuşma saymamalı.
    """
    n = int(sr * duration_ms / 1000.0)
    # Geniş bantlı pink-ish noise burst
    burst = np.random.randn(n).astype(np.float32)
    # Exponential decay
    t = np.linspace(0, 1, n)
    envelope = np.exp(-8 * t)
    return burst * envelope * 0.9


def generate_clapping_samples(n_files=60):
    """n_files adet alkış dosyası üretir."""
    count = 0
    for i in range(n_files):
        y = np.zeros(TARGET_LEN, dtype=np.float32)

        # Rastgele 2-4 alkış vuruşu
        n_claps = random.randint(2, 4)
        for c in range(n_claps):
            clap_pos = random.randint(0, TARGET_LEN - 3000)
            clap = make_clap(duration_ms=random.randint(40, 80))
            end = min(clap_pos + len(clap), TARGET_LEN)
            y[clap_pos:end] += clap[:end - clap_pos]

        # Hafif arka plan
        bg_level = random.uniform(0.005, 0.02)
        y += bg_level * np.random.randn(TARGET_LEN).astype(np.float32)

        y = np.clip(y, -1.0, 1.0)
        gain = random.uniform(0.6, 0.95)
        y *= gain

        out_path = os.path.join(OUT_DIR, f"clapping_{i:03d}.wav")
        safe_write(out_path, y)
        count += 1

    print(f"[Clapping] {count} alkış dosyası oluşturuldu.")
    return count


# ─── 3) Arka Plan / Ortam Sesleri ────────────────────────────────────────────

def make_white_noise(level=0.08):
    return (np.random.randn(TARGET_LEN) * level).astype(np.float32)


def make_pink_noise(level=0.06):
    """Pink noise: 1/f karakteri."""
    white = np.random.randn(TARGET_LEN).astype(np.float32)
    freqs = np.fft.rfftfreq(TARGET_LEN)
    freqs[0] = 1.0  # DC
    power = 1.0 / np.sqrt(freqs)
    power[0] = 0
    spectrum = np.fft.rfft(white)
    pink = np.fft.irfft(spectrum * power, n=TARGET_LEN).astype(np.float32)
    peak = np.max(np.abs(pink)) + 1e-9
    return pink / peak * level


def make_hum(freq=50.0, level=0.04):
    """AC hum gibi düşük frekanslı ses."""
    t = np.linspace(0, TARGET_LEN / SR, TARGET_LEN)
    y = (np.sin(2 * np.pi * freq * t) * level).astype(np.float32)
    # Hafif harmonikler
    y += (np.sin(2 * np.pi * freq * 2 * t) * level * 0.3).astype(np.float32)
    return y


def make_keyboard_typing(n_taps=20):
    """Klavye sesi: çok kısa impulsler."""
    y = np.zeros(TARGET_LEN, dtype=np.float32)
    for _ in range(n_taps):
        pos = random.randint(0, TARGET_LEN - 500)
        tap_len = random.randint(50, 200)
        tap = np.random.randn(tap_len).astype(np.float32)
        tap *= np.exp(-np.linspace(0, 5, tap_len))
        tap *= random.uniform(0.03, 0.12)
        end = min(pos + tap_len, TARGET_LEN)
        y[pos:end] += tap[:end - pos]
    return y


def generate_ambient_samples(n_files=40):
    """Ortam sesleri üretir."""
    count = 0
    generators = [
        ("whitenoise", lambda: make_white_noise(random.uniform(0.05, 0.12))),
        ("pinknoise",  lambda: make_pink_noise(random.uniform(0.04, 0.10))),
        ("hum",        lambda: make_hum(random.choice([50, 60, 100, 120]), random.uniform(0.02, 0.06))),
        ("typing",     lambda: make_keyboard_typing(random.randint(10, 30))),
    ]

    per_type = n_files // len(generators)
    for name, gen_fn in generators:
        for i in range(per_type):
            y = gen_fn()
            y = fix_length(y)
            # Küçük gain varyasyonu
            y = apply_gain(y, random.uniform(0.7, 1.0))
            out_path = os.path.join(OUT_DIR, f"ambient_{name}_{i:03d}.wav")
            safe_write(out_path, y)
            count += 1

    print(f"[Ambient] {count} ortam sesi dosyası oluşturuldu.")
    return count


# ─── 4) Karışık "Hey" + Türkçe Kelime kombinasyonları (sentez) ───────────────

def make_silence_gap(ms=200):
    return np.zeros(int(SR * ms / 1000.0), dtype=np.float32)


def make_simple_tone(freq=440.0, duration_ms=500, level=0.15):
    """Basit sinüs tonu — yüksek tonik sesler."""
    n = int(SR * duration_ms / 1000.0)
    t = np.linspace(0, n / SR, n)
    return (np.sin(2 * np.pi * freq * t) * level).astype(np.float32)


def generate_tonal_samples(n_files=30):
    """Müzik/melodi benzeri sesler — fonetik olarak farklı ama enerjili."""
    count = 0
    freqs = [220, 261, 330, 440, 523, 659, 784, 1000, 1200, 1500]
    for i in range(n_files):
        n_tones = random.randint(2, 4)
        segments = []
        for _ in range(n_tones):
            f = random.choice(freqs)
            dur = random.randint(100, 350)
            tone = make_simple_tone(f, dur, random.uniform(0.05, 0.20))
            segments.append(tone)
            segments.append(make_silence_gap(random.randint(30, 100)))
        y = np.concatenate(segments).astype(np.float32)
        y = fix_length(y)
        y = add_noise(y, random.uniform(0.005, 0.02))
        out_path = os.path.join(OUT_DIR, f"tonal_{i:03d}.wav")
        safe_write(out_path, y)
        count += 1

    print(f"[Tonal] {count} tonal ses dosyası oluşturuldu.")
    return count


# ─── 5) Snap / Finger-snap sesi ──────────────────────────────────────────────

def make_snap(sr=SR):
    """Parmak şıklatma: kısa impulsive ses."""
    n = int(sr * 0.05)  # 50 ms
    snap = np.random.randn(n).astype(np.float32)
    # Yüksek geçiren filtre etkisi
    snap = np.diff(snap, prepend=snap[0])
    env = np.exp(-np.linspace(0, 12, n))
    return snap * env * 0.7


def generate_snap_samples(n_files=20):
    count = 0
    for i in range(n_files):
        y = np.zeros(TARGET_LEN, dtype=np.float32)
        n_snaps = random.randint(1, 3)
        for _ in range(n_snaps):
            pos = random.randint(0, TARGET_LEN - 1000)
            snap = make_snap()
            end = min(pos + len(snap), TARGET_LEN)
            y[pos:end] += snap[:end - pos]
        y += make_white_noise(0.01)
        y = np.clip(y, -1.0, 1.0)
        out_path = os.path.join(OUT_DIR, f"snap_{i:03d}.wav")
        safe_write(out_path, y)
        count += 1
    print(f"[Snap] {count} snap dosyası oluşturuldu.")
    return count


# ─── Ana Fonksiyon ───────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("Hard Negative Üretimi Başlıyor")
    print(f"Çıktı dizini: {os.path.abspath(OUT_DIR)}")
    print("=" * 55)

    total = 0

    # 1) TTS sesler
    total += generate_tts_samples()

    # 2) Alkış
    total += generate_clapping_samples(n_files=60)

    # 3) Ortam sesleri
    total += generate_ambient_samples(n_files=40)

    # 4) Tonal sesler
    total += generate_tonal_samples(n_files=30)

    # 5) Snap
    total += generate_snap_samples(n_files=20)

    print("=" * 55)
    print(f"TOPLAM {total} hard negative dosyası oluşturuldu.")
    print(f"Klasör: {os.path.abspath(OUT_DIR)}")
    print("=" * 55)
    print("\nSonraki adım: python augment_audio.py && python build_dataset.py && python train_model.py")


if __name__ == "__main__":
    main()
