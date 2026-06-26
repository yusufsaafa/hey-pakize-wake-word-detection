import queue
import time
from collections import deque

import numpy as np
import sounddevice as sd

from exact_phrase import DEFAULT_MODEL_PATH, load_exact_phrase_bundle, predict_exact_phrase_probability

SR = 16000
HOP_SAMPLES = int(SR * 0.10)
WINDOW_SAMPLES = SR
RMS_THRESHOLD = 0.012
COOLDOWN_SECONDS = 2.5
END_SILENCE_CHUNKS = 2
MIN_UTTERANCE_SAMPLES = int(SR * 0.35)
MAX_UTTERANCE_SAMPLES = int(SR * 1.35)
RUNTIME_THRESHOLD = 0.82

audio_queue = queue.Queue()


def has_speech_activity(y):
    rms_val = float(np.sqrt(np.mean(np.square(y))) + 1e-9)
    if rms_val < RMS_THRESHOLD:
        return False

    zcr_val = float(np.mean(np.abs(np.diff(np.sign(y)))))
    if zcr_val > 0.8:
        return False
    if zcr_val < 0.015 and rms_val < 0.025:
        return False

    mean_y = float(np.mean(y))
    std_y = float(np.std(y)) + 1e-9
    kurtosis = float(np.mean(((y - mean_y) / std_y) ** 4))
    if kurtosis > 12.0:
        return False

    return True


def has_enough_voiced_frames(y):
    frame_size = int(SR * 0.03)
    hop = int(SR * 0.015)

    if len(y) < frame_size:
        return False

    voiced = 0
    for start in range(0, len(y) - frame_size + 1, hop):
        frame = y[start:start + frame_size]
        rms = float(np.sqrt(np.mean(np.square(frame))) + 1e-9)
        zcr = float(np.mean(np.abs(np.diff(np.sign(frame)))))
        if rms > RMS_THRESHOLD * 0.5 and 0.01 < zcr < 0.60:
            voiced += 1

    return voiced >= 3


def chunk_has_voice(y):
    rms = float(np.sqrt(np.mean(np.square(y))) + 1e-9)
    if rms < RMS_THRESHOLD * 0.45:
        return False

    zcr = float(np.mean(np.abs(np.diff(np.sign(y)))))
    return 0.005 < zcr < 0.75


def trim_to_active_speech(y):
    if len(y) == 0:
        return y

    frame_size = int(SR * 0.03)
    hop = int(SR * 0.01)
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
    threshold = max(RMS_THRESHOLD * 0.55, min(0.04, dynamic_threshold))
    active = np.where(rms_values >= threshold)[0]
    if active.size == 0:
        return y

    pad_before = int(SR * 0.05)
    pad_after = int(SR * 0.10)
    start_sample = max(0, starts[int(active[0])] - pad_before)
    end_sample = min(len(y), starts[int(active[-1])] + frame_size + pad_after)
    return y[start_sample:end_sample]


def fit_or_pad(y, target_len=WINDOW_SAMPLES):
    if len(y) < target_len:
        return np.pad(y, (0, target_len - len(y)))
    return y[:target_len]


def audio_callback(indata, frames, time_info, status):
    if status:
        print(status)
    audio_queue.put(indata.copy())


def main():
    exact_bundle = load_exact_phrase_bundle(DEFAULT_MODEL_PATH)
    exact_threshold = RUNTIME_THRESHOLD

    print("System is listening... Press Ctrl+C to exit")
    print(f"Exact phrase model: {DEFAULT_MODEL_PATH}")
    print(f"Threshold: {exact_threshold:.3f}")
    print("Only the full phrase 'Hey Pakize' is accepted.")

    preroll_chunks = deque(maxlen=4)
    active_utterance_chunks = []
    active_speech = False
    silence_chunks = 0
    last_trigger_time = 0.0

    with sd.InputStream(
        samplerate=SR,
        channels=1,
        dtype="float32",
        blocksize=HOP_SAMPLES,
        latency="low",
        callback=audio_callback,
    ):
        try:
            while True:
                chunk = audio_queue.get().flatten()
                preroll_chunks.append(chunk.copy())

                now = time.time()
                if now - last_trigger_time < COOLDOWN_SECONDS:
                    continue

                voiced_chunk = chunk_has_voice(chunk)
                if not active_speech:
                    if voiced_chunk:
                        active_speech = True
                        active_utterance_chunks = list(preroll_chunks)
                        silence_chunks = 0
                    continue

                active_utterance_chunks.append(chunk.copy())
                if voiced_chunk:
                    silence_chunks = 0
                else:
                    silence_chunks += 1

                utterance_samples = sum(len(part) for part in active_utterance_chunks)
                should_finalize = (
                    utterance_samples >= MAX_UTTERANCE_SAMPLES
                    or silence_chunks >= END_SILENCE_CHUNKS
                )
                if not should_finalize:
                    continue

                utterance = (
                    np.concatenate(active_utterance_chunks)
                    if active_utterance_chunks
                    else np.array([], dtype=np.float32)
                )
                active_utterance_chunks = []
                active_speech = False
                silence_chunks = 0

                trimmed = trim_to_active_speech(utterance)
                if len(trimmed) < MIN_UTTERANCE_SAMPLES:
                    continue

                segment = fit_or_pad(trimmed)
                seg_rms = float(np.sqrt(np.mean(np.square(segment))) + 1e-9)
                if seg_rms < RMS_THRESHOLD * 0.6:
                    continue

                try:
                    exact_prob = predict_exact_phrase_probability(exact_bundle, segment)
                except Exception as exc:
                    print(f"[Exact] prediction error: {exc}")
                    continue

                print(f"[Exact] probability={exact_prob:.4f}")
                if exact_prob >= exact_threshold:
                    print(f">>> Hey Pakize detected! (exact={exact_prob:.3f})")
                    print("Pakize: How can I help you")
                    last_trigger_time = time.time()

        except KeyboardInterrupt:
            pass
        finally:
            print("\nClosed.")


if __name__ == "__main__":
    main()
