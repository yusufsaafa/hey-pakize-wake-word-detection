"""
generate_hey_negatives.py
--------------------------
pyttsx3 kullanarak "Hey [isim]" formatında Türkçe negatif ses dosyaları üretir.
Dosyalar doğrudan data/negative/ klasörüne kaydedilir.
Sonrasında build_dataset.py ve train_model.py çalıştırılmalıdır.
"""

import os
import time
import pyttsx3
import numpy as np
import soundfile as sf
import librosa

OUT_DIR = "data/negative"
SR = 16000
DURATION = 1.0
TARGET_LEN = int(SR * DURATION)

# "Hey Pakize"ye sesçe yakın isimler + farklı yapılar
HEY_PHRASES = [
    # Tek heceli / kısa isimler
    "Hey Salih", "Hey Görkem", "Hey Mustafa", "Hey Mehmet", "Hey Ahmet",
    "Hey Ayşe", "Hey Fatma", "Hey Zeynep", "Hey Elif", "Hey Emre",
    "Hey Burak", "Hey Caner", "Hey Deniz", "Hey Ece", "Hey Furkan",
    "Hey Gökhan", "Hey Hasan", "Hey İrem", "Hey Kaan", "Hey Leyla",
    "Hey Murat", "Hey Nil", "Hey Onur", "Hey Pınar", "Hey Rıza",
    "Hey Seda", "Hey Tarık", "Hey Umut", "Hey Volkan", "Hey Yasemin",
    "Hey Zafer", "Hey Berk", "Hey Can", "Hey Dilan", "Hey Enver",
    "Hey Filiz", "Hey Güneş", "Hey Hale", "Hey İpek", "Hey Jem",
    # Benzer fonetik yapı (P ile başlayanlar)
    "Hey Pakın", "Hey Pelin", "Hey Pınar", "Hey Polat", "Hey Pervin",
    # Çift kelimeli benzer yapılar
    "Hey Saliha", "Hey Görkemli", "Hey Mustapha",
    # Sadece "Hey" veya kısa ifadeler
    "Hey", "Hey ya", "Hey sen", "Hey orada", "Hey dur",
    "Hoy", "Hoy bak", "Hay", "Haydi",
    # Benzer sesçe ama farklı
    "Hep bakize", "Hey dakika", "Hey kapıcı",
]

os.makedirs(OUT_DIR, exist_ok=True)

engine = pyttsx3.init()
engine.setProperty("rate", 160)

# Türkçe ses varsa kullan
voices = engine.getProperty("voices")
turkish_voice = None
for v in voices:
    if "tur" in v.id.lower() or "tr" in v.id.lower() or "turk" in v.name.lower():
        turkish_voice = v.id
        break

if turkish_voice:
    engine.setProperty("voice", turkish_voice)
    print(f"[OK] Türkçe ses bulundu: {turkish_voice}")
else:
    print("[UYARI] Türkçe ses bulunamadı, varsayılan kullanılıyor.")
    # İngilizce sesleri de dene — fonetik olarak yeterli
    for v in voices:
        if "zira" in v.name.lower() or "david" in v.name.lower() or "mark" in v.name.lower():
            engine.setProperty("voice", v.id)
            break

TMP_WAV = "_tmp_tts_output.wav"

total = 0

for phrase in HEY_PHRASES:
    # Temiz dosya adı
    safe_name = phrase.replace(" ", "_").replace("ı", "i").replace("ğ", "g") \
                      .replace("ü", "u").replace("ö", "o").replace("ş", "s") \
                      .replace("ç", "c").replace("İ", "I").replace("Ğ", "G") \
                      .replace("Ü", "U").replace("Ö", "O").replace("Ş", "S") \
                      .replace("Ç", "C")
    out_path = os.path.join(OUT_DIR, f"tts_{safe_name}.wav")

    # Zaten varsa atla
    if os.path.exists(out_path):
        print(f"[SKIP] {out_path} zaten var.")
        continue

    try:
        engine.save_to_file(phrase, TMP_WAV)
        engine.runAndWait()
        time.sleep(0.1)

        if not os.path.exists(TMP_WAV) or os.path.getsize(TMP_WAV) < 1000:
            print(f"[HATA] {phrase}: dosya oluşturulamadı veya boş.")
            continue

        # Yükle, 16kHz'e dönüştür, 1 sn uzunluğa getir
        y, _ = librosa.load(TMP_WAV, sr=SR, mono=True)
        if len(y) < SR // 4:  # 250ms'den kısaysa atla
            print(f"[HATA] {phrase}: ses çok kısa ({len(y)} sample)")
            continue

        if len(y) < TARGET_LEN:
            y = np.pad(y, (0, TARGET_LEN - len(y)))
        else:
            y = y[:TARGET_LEN]

        y = librosa.util.normalize(y)
        sf.write(out_path, y.astype(np.float32), SR, subtype="PCM_16")
        print(f"[OK] {out_path}")
        total += 1

    except Exception as e:
        print(f"[HATA] {phrase}: {e}")

# Geçici dosyayı temizle
if os.path.exists(TMP_WAV):
    os.remove(TMP_WAV)

print(f"\nTamamlandı. {total} yeni negatif dosya eklendi → {OUT_DIR}/")
print("Şimdi şunları çalıştır:")
print("  python build_dataset.py")
print("  python train_model.py")
