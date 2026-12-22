
"""Reliable Windows SAPI5 speech worker.
Creates a fresh engine for every speech job.
"""

import queue
import threading
import re

_jobs = queue.Queue()
_worker = None
_worker_lock = threading.Lock()
_ready = threading.Event()
_engine_error = None

_cancel_generation = 0
_generation_lock = threading.Lock()


def _split_for_speech(text, max_chars=260):
    text = re.sub(r"\s+", " ", str(text or "")).strip()

    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current = ""

    for sentence in sentences:
        while len(sentence) > max_chars:
            cut = sentence.rfind(" ", 0, max_chars)

            if cut < 1:
                cut = max_chars

            piece = sentence[:cut].strip()
            sentence = sentence[cut:].strip()

            if current:
                chunks.append(current)
                current = ""

            if piece:
                chunks.append(piece)

        if not sentence:
            continue

        candidate = f"{current} {sentence}".strip()

        if len(candidate) > max_chars and current:
            chunks.append(current)
            current = sentence
        else:
            current = candidate

    if current:
        chunks.append(current)

    return chunks


def _speak_once(text):
    import pyttsx3

    engine = None

    try:
        engine = pyttsx3.init("sapi5")
        engine.setProperty("rate", 155)
        engine.setProperty("volume", 1.0)

        engine.say(text)
        engine.runAndWait()

    finally:
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass

            del engine


def _speech_worker():
    global _engine_error

    _ready.set()

    while True:
        job = _jobs.get()

        if job is None:
            _jobs.task_done()
            break

        text, generation, done = job

        try:
            with _generation_lock:
                current_generation = _cancel_generation

            if generation == current_generation:
                print("VisionMate:", text)
                _speak_once(text)

        except Exception as exc:
            _engine_error = str(exc)
            print("TTS playback error:", exc)

        finally:
            done.set()
            _jobs.task_done()


def _ensure_worker():
    global _worker

    with _worker_lock:
        if _worker is None or not _worker.is_alive():
            _ready.clear()

            _worker = threading.Thread(
                target=_speech_worker,
                daemon=True,
                name="VisionMateSpeech"
            )

            _worker.start()

    _ready.wait(timeout=10)


def speak(text, wait=True):
    chunks = _split_for_speech(text)

    if not chunks:
        return

    _ensure_worker()

    with _generation_lock:
        generation = _cancel_generation

    for chunk in chunks:
        done = threading.Event()

        _jobs.put((chunk, generation, done))

        if wait:
            done.wait()

            with _generation_lock:
                if generation != _cancel_generation:
                    break


def stop_speaking():
    global _cancel_generation

    with _generation_lock:
        _cancel_generation += 1

    while True:
        try:
            job = _jobs.get_nowait()
        except queue.Empty:
            break

        if job is not None:
            job[2].set()

        _jobs.task_done()


def get_audio_status():
    return {
        "worker_started": _worker is not None and _worker.is_alive(),
        "ready": _ready.is_set(),
        "initialization_error": _engine_error,
        "queued_chunks": _jobs.qsize()
    }
