import tkinter as tk
from tkinter import ttk
import threading
import queue
import time
import math
import random
from collections import deque

import numpy as np
import pandas as pd
import sounddevice as sd
import librosa
import joblib
from exact_phrase import (
    DEFAULT_MODEL_PATH as DEFAULT_EXACT_MODEL_PATH,
    load_exact_phrase_bundle,
    predict_exact_phrase_probability,
)

try:
    import pyttsx3
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False


class WakeWordGUI:
    SR = 16000
    WINDOW_DURATION = 1.0
    WINDOW_SAMPLES = int(SR * WINDOW_DURATION)
    CONFIRM_DURATION = 1.0          # Must match WINDOW_DURATION so features align with training
    CONFIRM_SAMPLES = int(SR * CONFIRM_DURATION)
    HOP_SAMPLES = int(SR * 0.10)   # 100 ms hop for faster response
    N_MFCC = 20
    MODEL_PATH = "models/wakeword_model.joblib"
    EXACT_MODEL_PATH = DEFAULT_EXACT_MODEL_PATH

    def __init__(self, root):
        self.root = root
        self.root.title("Pakize Assistant")
        self.root.geometry("920x640")
        self.root.configure(bg="#050816")
        self.root.minsize(820, 560)

        self.audio_queue = queue.Queue()
        self.ui_queue = queue.Queue()
        self.stream = None
        self.running = False
        self.buffer = np.array([], dtype=np.float32)
        self.listening_started_at = None
        self.last_trigger_time = 0.0
        self.last_candidate_segment = None
        self.hit_scores = []
        self.min_avg_score = 0.80

        self.cooldown_seconds = 2.5
        self.required_hits = 1
        self.rms_threshold = 0.012         # Enerji eşiği
        self.score_threshold = 0.82
        self.confirm_score_threshold = 0.82
        self.min_avg_score = 0.82
        self.end_silence_chunks = 2
        self.min_utterance_samples = int(self.SR * 0.35)
        self.max_utterance_samples = int(self.SR * 1.35)
        self.preroll_chunks = deque(maxlen=4)
        self.active_utterance_chunks = []
        self.active_speech = False
        self.silence_chunks = 0
        self.animation_phase = 0.0
        self.pulse_strength = 0.15

        self.status_var = tk.StringVar(value="Ready")
        self.subtitle_var = tk.StringVar(value="Press Start and Pakize will listen to you.")
        self.detect_var = tk.StringVar(value="No detection yet")
        self.energy_var = tk.StringVar(value="Volume: low")

        self.consecutive_hits = 0
        self.tts_lock = threading.Lock()

        self.load_model()
        self.setup_tts()
        self.build_ui()
        self.animate_orb()
        self.process_ui_queue()

    def load_model(self):
        try:
            self.model = joblib.load(self.MODEL_PATH)
            self.model_loaded = True
        except Exception as e:
            self.model_loaded = False
            self.model_error = str(e)

        try:
            self.exact_phrase_bundle = load_exact_phrase_bundle(self.EXACT_MODEL_PATH)
            self.exact_phrase_loaded = True
            self.exact_phrase_threshold = 0.82
            self.score_threshold = self.exact_phrase_threshold
            self.confirm_score_threshold = self.exact_phrase_threshold
            self.min_avg_score = self.exact_phrase_threshold
        except Exception as e:
            self.exact_phrase_loaded = False
            self.exact_phrase_error = str(e)

    def setup_tts(self):
        self.tts = None
        if TTS_AVAILABLE:
            try:
                self.tts = pyttsx3.init()
                self.tts.setProperty("rate", 210)
            except Exception:
                self.tts = None

    def build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure("TButton", font=("Segoe UI", 12, "bold"), padding=10)

        top = tk.Frame(self.root, bg="#050816")
        top.pack(fill="both", expand=True, padx=20, pady=20)

        left = tk.Frame(top, bg="#050816")
        left.pack(side="left", fill="both", expand=True)

        right = tk.Frame(top, bg="#0a1024", highlightthickness=1, highlightbackground="#1b2a52")
        right.pack(side="right", fill="y", padx=(20, 0))
        right.config(width=290)
        right.pack_propagate(False)

        title = tk.Label(left, text="Pakize", font=("Segoe UI", 28, "bold"), fg="#eaf2ff", bg="#050816")
        title.pack(anchor="w")

        subtitle = tk.Label(left, textvariable=self.subtitle_var, font=("Segoe UI", 12), fg="#9fb4d9", bg="#050816")
        subtitle.pack(anchor="w", pady=(4, 14))

        self.canvas = tk.Canvas(left, width=560, height=420, bg="#050816", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        controls = tk.Frame(left, bg="#050816")
        controls.pack(fill="x", pady=(14, 0))

        self.start_btn = ttk.Button(controls, text="Start Listening", command=self.start_listening)
        self.start_btn.pack(side="left")

        self.stop_btn = ttk.Button(controls, text="Stop", command=self.stop_listening)
        self.stop_btn.pack(side="left", padx=10)
        self.stop_btn.state(["disabled"])

        status_line = tk.Frame(left, bg="#050816")
        status_line.pack(fill="x", pady=(12, 0))

        tk.Label(status_line, text="Status:", font=("Segoe UI", 11, "bold"), fg="#dbe8ff", bg="#050816").pack(side="left")
        tk.Label(status_line, textvariable=self.status_var, font=("Segoe UI", 11), fg="#75d8ff", bg="#050816").pack(side="left", padx=(8, 0))
        tk.Label(status_line, text="•", font=("Segoe UI", 12), fg="#4b678d", bg="#050816").pack(side="left", padx=10)
        tk.Label(status_line, textvariable=self.energy_var, font=("Segoe UI", 11), fg="#9fb4d9", bg="#050816").pack(side="left")

        side_title = tk.Label(right, text="Live Feed", font=("Segoe UI", 18, "bold"), fg="#eaf2ff", bg="#0a1024")
        side_title.pack(anchor="w", padx=16, pady=(16, 8))

        self.detect_label = tk.Label(
            right,
            textvariable=self.detect_var,
            font=("Segoe UI", 12, "bold"),
            fg="#87f4ff",
            bg="#0a1024",
            justify="left",
            wraplength=250
        )
        self.detect_label.pack(anchor="w", padx=16, pady=(0, 12))

        log_frame = tk.Frame(right, bg="#0a1024")
        log_frame.pack(fill="both", expand=True, padx=16, pady=(0, 12))

        self.log = tk.Text(
            log_frame,
            bg="#08101f",
            fg="#dce8ff",
            insertbackground="#dce8ff",
            relief="flat",
            font=("Consolas", 10),
            wrap="word"
        )
        self.log.pack(fill="both", expand=True)
        self.log.insert("end", "[System] UI is ready.\n")
        if self.model_loaded:
            self.log.insert("end", "[Model] wakeword_model.joblib loaded.\n")
        else:
            self.log.insert("end", f"[Error] Model could not be loaded: {getattr(self, 'model_error', 'Unknown error')}\n")
        if self.exact_phrase_loaded:
            self.log.insert(
                "end",
                f"[Exact] exact_phrase_model.joblib loaded (threshold={self.exact_phrase_threshold:.3f}).\n",
            )
        else:
            self.log.insert(
                "end",
                f"[Error] Exact phrase model could not be loaded: {getattr(self, 'exact_phrase_error', 'Unknown error')}\n",
            )
        self.log.config(state="disabled")

        info = tk.Label(
            right,
            text="The system replies only to the exact phrase 'Hey Pakize'. Similar phrases are rejected.",
            font=("Segoe UI", 10),
            fg="#8da3c5",
            bg="#0a1024",
            justify="left",
            wraplength=250
        )
        info.pack(anchor="w", padx=16, pady=(0, 16))

    def log_message(self, text):
        self.log.config(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    def fit_or_pad(self, y, target_len=None):
        if target_len is None:
            target_len = self.WINDOW_SAMPLES
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        else:
            y = y[:target_len]
        return y

    def extract_features(self, y, target_len=None):
        y = self.fit_or_pad(y, target_len=target_len)
        y = librosa.util.normalize(y)

        mfcc = librosa.feature.mfcc(y=y, sr=self.SR, n_mfcc=self.N_MFCC)
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        zcr = librosa.feature.zero_crossing_rate(y)
        rms = librosa.feature.rms(y=y)
        centroid = librosa.feature.spectral_centroid(y=y, sr=self.SR)

        feat_parts = []
        for block in [mfcc, delta, delta2]:
            feat_parts.append(np.mean(block, axis=1))
            feat_parts.append(np.std(block, axis=1))
        for block in [zcr, rms, centroid]:
            feat_parts.append(np.mean(block, axis=1))
            feat_parts.append(np.std(block, axis=1))

        features = np.concatenate(feat_parts).astype(np.float32)

        if hasattr(self.model, "feature_names_in_"):
            cols = list(self.model.feature_names_in_)
            if len(cols) == len(features):
                return pd.DataFrame([features], columns=cols)

        return features.reshape(1, -1)

    def estimate_energy(self, y):
        rms = float(np.sqrt(np.mean(np.square(y))) + 1e-9)
        if rms < 0.015:
            return "very low", 0.10
        if rms < 0.03:
            return "low", 0.18
        if rms < 0.07:
            return "medium", 0.38
        return "high", 0.62

    def has_speech_activity(self, y):
        """Gelişmiş VAD: enerji + ZCR + kurtosis tabanlı konuşma tespiti.

        Alkış ve parmak şıklatma gibi impulsive sesleri kurtosis ile ayırır.
        """
        rms = float(np.sqrt(np.mean(np.square(y))) + 1e-9)
        if rms < self.rms_threshold:
            return False

        # ZCR ile konuşma / gürültü ayrımı
        zcr = float(np.mean(np.abs(np.diff(np.sign(y)))))

        # Çok yüksek ZCR = beyaz gürültü, fan vs.
        if zcr > 0.8:
            return False

        # Çok düşük ZCR + düşük enerji = sessizlik
        if zcr < 0.015 and rms < 0.025:
            return False

        # ── Kurtosis tabanlı impulsive ses tespiti ──────────────────────────
        # Alkış, şıklatma, tıklama gibi seslerin kurtosis değeri çok yüksek
        # (>10), konuşma ise genelde 3–8 arasında kalır.
        mean_y = float(np.mean(y))
        std_y = float(np.std(y)) + 1e-9
        kurtosis = float(np.mean(((y - mean_y) / std_y) ** 4))
        if kurtosis > 12.0:
            return False

        # ── Enerji varyasyonu kontrolü ─────────────────────────────────────
        # Alkış: enerji anlık patlama yapar, ortalama düşük kalır.
        # Konuşmada enerji daha dağınık ve süreklidir.
        frame_size = self.SR // 10  # 100 ms
        n_frames = len(y) // frame_size
        if n_frames >= 3:
            frame_rms = np.array([
                np.sqrt(np.mean(np.square(y[i * frame_size:(i + 1) * frame_size])) + 1e-9)
                for i in range(n_frames)
            ])
            peak_to_mean = float(np.max(frame_rms)) / (float(np.mean(frame_rms)) + 1e-9)
            # Çok yüksek peak-to-mean = impulsive/alkış
            if peak_to_mean > 8.0:
                return False

        return True

    def audio_callback(self, indata, frames, time_info, status):
        if status:
            return
        self.audio_queue.put(indata.copy())

    def start_listening(self):
        if not self.exact_phrase_loaded:
            self.status_var.set("Model not loaded")
            self.subtitle_var.set("Please train the models using train_model.py first.")
            return
        if self.running:
            return

        try:
            self.stream = sd.InputStream(
                samplerate=self.SR,
                channels=1,
                dtype="float32",
                blocksize=self.HOP_SAMPLES,
                latency="low",
                callback=self.audio_callback
            )
            self.stream.start()
        except Exception as e:
            self.status_var.set("Microphone Error")
            self.subtitle_var.set("Could not open microphone. Check Windows microphone permissions.")
            self.log_message(f"[Error] Microphone could not be started: {e}")
            return

        self.running = True
        self.buffer = np.array([], dtype=np.float32)
        self.consecutive_hits = 0
        self.preroll_chunks.clear()
        self.active_utterance_chunks = []
        self.active_speech = False
        self.silence_chunks = 0
        self.listening_started_at = time.time()
        self.status_var.set("Listening")
        self.subtitle_var.set("Waiting for 'Hey Pakize' command...")
        self.detect_var.set("Active listening started")
        self.start_btn.state(["disabled"])
        self.stop_btn.state(["!disabled"])
        self.log_message("[System] Listening started.")

        self.worker = threading.Thread(target=self.listen_loop, daemon=True)
        self.worker.start()

    def stop_listening(self):
        self.running = False
        try:
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
        except Exception:
            pass
        self.stream = None
        self.preroll_chunks.clear()
        self.active_utterance_chunks = []
        self.active_speech = False
        self.silence_chunks = 0
        self.status_var.set("Stopped")
        self.subtitle_var.set("Listening stopped.")
        self.detect_var.set("Listening stopped")
        self.energy_var.set("Volume: -")
        self.start_btn.state(["!disabled"])
        self.stop_btn.state(["disabled"])
        self.log_message("[System] Listening stopped.")

    def speak_reply(self, text):
        if self.tts is None:
            return
        with self.tts_lock:
            try:
                self.tts.stop()
                self.tts.say(text)
                self.tts.runAndWait()
            except Exception:
                pass

    def trigger_detected(self):
        now_text = time.strftime("%H:%M:%S")
        reply = "How can I help you"
        self.ui_queue.put(("detected", now_text, reply))
        threading.Thread(target=self.speak_reply, args=(reply,), daemon=True).start()
        self.last_candidate_segment = None

    def predict_score(self, feats):
        pred = int(self.model.predict(feats)[0])
        score = None

        # 1) Pipeline üzerinde doğrudan decision_function
        if hasattr(self.model, "decision_function"):
            try:
                score = float(self.model.decision_function(feats)[0])
            except Exception:
                score = None

        # 2) Pipeline.named_steps içinden clf'in decision_function'ı
        if score is None and hasattr(self.model, "named_steps") and "clf" in self.model.named_steps:
            clf = self.model.named_steps["clf"]
            scaler = self.model.named_steps.get("scaler", None)
            x_input = feats.values if hasattr(feats, "values") else feats
            x_scaled = scaler.transform(x_input) if scaler is not None else x_input
            if hasattr(clf, "decision_function"):
                try:
                    score = float(clf.decision_function(x_scaled)[0])
                except Exception:
                    score = None

        # 3) predict_proba fallback (RandomForest, LogisticRegression vs.)
        if score is None:
            proba_fn = None
            if hasattr(self.model, "predict_proba"):
                proba_fn = self.model.predict_proba
            elif hasattr(self.model, "named_steps") and "clf" in self.model.named_steps:
                clf = self.model.named_steps["clf"]
                scaler = self.model.named_steps.get("scaler", None)
                x_input = feats.values if hasattr(feats, "values") else feats
                x_scaled = scaler.transform(x_input) if scaler is not None else x_input
                if hasattr(clf, "predict_proba"):
                    try:
                        proba = clf.predict_proba(x_scaled)[0]
                        # Pozitif sınıf olasılığını 0–1 aralığında döndür;
                        # score_threshold ile karşılaştırılabilmesi için
                        # 0.5 merkezli bir skor dönüşümü: (p - 0.5) * 2
                        p_pos = float(proba[1]) if len(proba) > 1 else float(proba[0])
                        score = (p_pos - 0.5) * 2.0   # -1.0 … +1.0 aralığına normalize
                    except Exception:
                        score = None

            if proba_fn is not None and score is None:
                try:
                    proba = proba_fn(feats)[0]
                    p_pos = float(proba[1]) if len(proba) > 1 else float(proba[0])
                    score = (p_pos - 0.5) * 2.0
                except Exception:
                    score = None

        # 4) Son çare — sabit değer (score threshold'u devre dışı bırakır)
        if score is None:
            score = 1.0 if pred == 1 else -1.0

        return pred, score

    def exact_phrase_probability(self, segment):
        if not self.exact_phrase_loaded:
            return 0.0
        return predict_exact_phrase_probability(self.exact_phrase_bundle, segment)

    def chunk_has_voice(self, y):
        rms = float(np.sqrt(np.mean(np.square(y))) + 1e-9)
        if rms < self.rms_threshold * 0.45:
            return False

        zcr = float(np.mean(np.abs(np.diff(np.sign(y)))))
        return 0.005 < zcr < 0.75

    def trim_to_active_speech(self, y):
        if len(y) == 0:
            return y

        frame_size = int(self.SR * 0.03)
        hop = int(self.SR * 0.01)
        if len(y) < frame_size:
            return y

        starts = list(range(0, len(y) - frame_size + 1, hop))
        rms_values = np.array(
            [
                np.sqrt(np.mean(np.square(y[start:start + frame_size])) + 1e-9)
                for start in starts
            ],
            dtype=np.float32,
        )
        if rms_values.size == 0:
            return y

        dynamic_threshold = float(np.percentile(rms_values, 75)) * 0.50
        threshold = max(self.rms_threshold * 0.55, min(0.04, dynamic_threshold))
        active = np.where(rms_values >= threshold)[0]
        if active.size == 0:
            return y

        pad_before = int(self.SR * 0.05)
        pad_after = int(self.SR * 0.10)
        start_sample = max(0, starts[int(active[0])] - pad_before)
        end_sample = min(len(y), starts[int(active[-1])] + frame_size + pad_after)
        return y[start_sample:end_sample]

    def reset_utterance_state(self):
        self.active_utterance_chunks = []
        self.active_speech = False
        self.silence_chunks = 0

    def confirm_detection(self):
        if self.last_candidate_segment is None:
            return False

        segment = self.fit_or_pad(self.last_candidate_segment, target_len=self.CONFIRM_SAMPLES)
        seg_rms = float(np.sqrt(np.mean(np.square(segment))) + 1e-9)

        if seg_rms < self.rms_threshold:
            return False

        try:
            score = self.exact_phrase_probability(segment)
        except Exception:
            return False

        return score >= self.confirm_score_threshold

    def listen_loop(self):
        while self.running:
            try:
                chunk = self.audio_queue.get(timeout=0.3).flatten()
            except queue.Empty:
                continue

            self.preroll_chunks.append(chunk.copy())
            energy_text, pulse = self.estimate_energy(chunk)
            self.ui_queue.put(("energy", energy_text, pulse))

            now = time.time()
            if now - self.last_trigger_time < self.cooldown_seconds:
                continue

            voiced_chunk = self.chunk_has_voice(chunk)
            if not self.active_speech:
                if voiced_chunk:
                    self.active_speech = True
                    self.active_utterance_chunks = list(self.preroll_chunks)
                    self.silence_chunks = 0
                continue

            self.active_utterance_chunks.append(chunk.copy())
            if voiced_chunk:
                self.silence_chunks = 0
            else:
                self.silence_chunks += 1

            utterance_samples = sum(len(part) for part in self.active_utterance_chunks)
            should_finalize = (
                utterance_samples >= self.max_utterance_samples
                or self.silence_chunks >= self.end_silence_chunks
            )
            if not should_finalize:
                continue

            utterance = np.concatenate(self.active_utterance_chunks) if self.active_utterance_chunks else np.array([], dtype=np.float32)
            self.reset_utterance_state()
            trimmed = self.trim_to_active_speech(utterance)
            if len(trimmed) < self.min_utterance_samples:
                self.ui_queue.put(("score", 0.0, 0))
                continue

            segment = self.fit_or_pad(trimmed, target_len=self.WINDOW_SAMPLES)
            seg_rms = float(np.sqrt(np.mean(np.square(segment))) + 1e-9)
            if seg_rms < self.rms_threshold * 0.6:
                self.ui_queue.put(("score", 0.0, 0))
                continue

            try:
                exact_prob = self.exact_phrase_probability(segment)
            except Exception:
                self.ui_queue.put(("score", 0.0, 0))
                continue

            self.ui_queue.put(("score", exact_prob, 1 if exact_prob >= self.score_threshold else 0))

            if exact_prob >= self.score_threshold:
                self.last_candidate_segment = segment.copy()
                if self.confirm_detection():
                    self.last_trigger_time = time.time()
                    self.buffer = np.array([], dtype=np.float32)
                    self.trigger_detected()
                self.last_candidate_segment = None

    def process_ui_queue(self):
        try:
            while True:
                item = self.ui_queue.get_nowait()
                action = item[0]

                if action == "energy":
                    energy_text, pulse = item[1], item[2]
                    self.energy_var.set(f"Volume: {energy_text}")
                    self.pulse_strength = pulse

                elif action == "score":
                    score, hits = item[1], item[2]
                    matched = score >= self.score_threshold
                    label = "EXACT MATCH" if matched else "listening"
                    color = "#00ff88" if matched else "#ff6666"
                    self.log_message(
                        f"[Exact] {label}  prob={score:.4f}  threshold={self.score_threshold:.3f}  hits={hits}/{self.required_hits}"
                    )
                    self.detect_var.set(
                        f"Exact phrase: {label}\nProbability: {score:.4f}\nHits: {hits} / {self.required_hits}"
                    )
                    self.detect_label.config(fg=color)

                elif action == "detected":
                    clock_text, reply = item[1], item[2]
                    self.status_var.set("Wake word detected")
                    self.subtitle_var.set("'Hey Pakize' detected.")
                    self.detect_var.set(f"{clock_text} • Hey Pakize detected\nPakize: {reply}")
                    self.detect_label.config(fg="#87f4ff")
                    self.log_message(f"[Detected {clock_text}] Hey Pakize")
                    self.log_message(f"[Pakize] {reply}")
                    self.pulse_strength = 0.90
                    self.root.after(900, self.restore_listening_state)
        except queue.Empty:
            pass

        self.root.after(40, self.process_ui_queue)

    def restore_listening_state(self):
        if self.running:
            self.status_var.set("Listening")
            self.subtitle_var.set("Waiting for 'Hey Pakize' command...")

    def has_enough_voiced_frames(self, y):
        frame_size = int(self.SR * 0.03)  # 30 ms
        hop = int(self.SR * 0.015)  # 15 ms

        if len(y) < frame_size:
            return False

        rms_values = []
        zcr_values = []

        for start in range(0, len(y) - frame_size + 1, hop):
            frame = y[start:start + frame_size]
            rms = float(np.sqrt(np.mean(np.square(frame))) + 1e-9)
            zcr = float(np.mean(np.abs(np.diff(np.sign(frame)))))
            rms_values.append(rms)
            zcr_values.append(zcr)

        voiced = 0
        for rms, zcr in zip(rms_values, zcr_values):
            if rms > self.rms_threshold * 0.5 and 0.01 < zcr < 0.60:
                voiced += 1

        return voiced >= 3

    def animate_orb(self):
        self.canvas.delete("all")

        w = max(self.canvas.winfo_width(), 560)
        h = max(self.canvas.winfo_height(), 420)
        cx, cy = w / 2, h / 2

        self.animation_phase += 0.08
        base = 62 + 8 * math.sin(self.animation_phase * 1.2)
        pulse = 1 + self.pulse_strength * (0.45 + 0.55 * math.sin(self.animation_phase * 2.3))
        r = base * pulse

        ring_specs = [
            (r + 90 + 12 * math.sin(self.animation_phase * 0.8), "#102348"),
            (r + 60 + 10 * math.sin(self.animation_phase * 1.1 + 1.3), "#16376e"),
            (r + 30 + 8 * math.sin(self.animation_phase * 1.5 + 0.4), "#2257a6"),
        ]
        for radius, color in ring_specs:
            self.canvas.create_oval(cx - radius, cy - radius, cx + radius, cy + radius, outline=color, width=3)

        for i in range(3):
            radius = r + 10 * i + 18 * math.sin(self.animation_phase * 1.8 + i)
            self.canvas.create_oval(cx - radius, cy - radius, cx + radius, cy + radius, outline="#59d8ff", width=1)

        for extra, color in [(32, "#123a70"), (20, "#1f6fd1"), (8, "#66d7ff")]:
            radius = r + extra
            self.canvas.create_oval(cx - radius, cy - radius, cx + radius, cy + radius, fill=color, outline="")

        inner = max(30, r - 8)
        self.canvas.create_oval(cx - inner, cy - inner, cx + inner, cy + inner, fill="#c7f6ff", outline="")

        for i in range(10):
            angle = self.animation_phase * 0.8 + i * (math.pi / 5)
            pr = r + 55 + 14 * math.sin(self.animation_phase * 2 + i)
            px = cx + pr * math.cos(angle)
            py = cy + pr * math.sin(angle)
            s = 2 + (i % 3)
            self.canvas.create_oval(px - s, py - s, px + s, py + s, fill="#90ecff", outline="")

        label_text = "LISTENING" if self.running else "STANDBY"
        self.canvas.create_text(cx, cy + 145, text=label_text, fill="#dcecff", font=("Segoe UI", 16, "bold"))

        if self.running and self.listening_started_at:
            elapsed = int(time.time() - self.listening_started_at)
            mm, ss = divmod(elapsed, 60)
            self.canvas.create_text(cx, cy + 176, text=f"{mm:02d}:{ss:02d}", fill="#88a8d5", font=("Consolas", 14))

        self.root.after(30, self.animate_orb)


def main():
    root = tk.Tk()
    app = WakeWordGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
