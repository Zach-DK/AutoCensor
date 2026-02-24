from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from faster_whisper import WhisperModel
from scipy.signal import resample_poly

from audio_pipeline import RingBuffer, SAMPLE_RATE

WINDOW_SECONDS = 5.0
PROCESS_INTERVAL = 0.3  # seconds between STT runs


@dataclass
class RecognizedWord:
    word: str
    start_time: float   # seconds relative to window start
    end_time: float
    confidence: float
    abs_start_sample: int  # absolute position in ring buffer
    abs_end_sample: int


class STTEngine:
    """Runs faster-whisper in a loop on a sliding window from the ring buffer."""

    def __init__(
        self,
        model_size: str = "base.en",
        use_cuda: bool = True,
        on_words: Callable[[list[RecognizedWord]], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ):
        self._on_words = on_words or (lambda w: None)
        self._on_status = on_status or (lambda s: None)
        self._model_size = model_size
        self._use_cuda = use_cuda
        self._model: WhisperModel | None = None
        self._ring: RingBuffer | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._last_process_time: float = 0.0

    def load_model(self) -> None:
        device = "cuda" if self._use_cuda else "cpu"
        compute = "float16" if self._use_cuda else "int8"
        self._on_status(f"Loading model {self._model_size} on {device}...")
        self._model = WhisperModel(
            self._model_size,
            device=device,
            compute_type=compute,
        )
        self._on_status(f"Model loaded ({self._model_size}, {device})")

    def start(self, ring: RingBuffer) -> None:
        if self._model is None:
            self.load_model()
        self._ring = ring
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None

    @property
    def last_process_time(self) -> float:
        return self._last_process_time

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            try:
                self._process_window()
            except Exception as e:
                self._on_status(f"STT error: {e}")
            elapsed = time.perf_counter() - t0
            self._last_process_time = elapsed
            sleep_time = max(0, PROCESS_INTERVAL - elapsed)
            self._stop_event.wait(sleep_time)

    def _process_window(self) -> None:
        if self._ring is None or self._model is None:
            return

        audio_48k, abs_start = self._ring.read_window(WINDOW_SECONDS)
        if len(audio_48k) < SAMPLE_RATE * 0.5:
            return

        audio_16k = resample_poly(audio_48k.astype(np.float64), 1, 3).astype(np.float32)

        segments, _ = self._model.transcribe(
            audio_16k,
            language="en",
            word_timestamps=True,
            vad_filter=True,
            beam_size=1,
            best_of=1,
        )

        words: list[RecognizedWord] = []
        for segment in segments:
            if segment.words is None:
                continue
            for w in segment.words:
                words.append(RecognizedWord(
                    word=w.word.strip(),
                    start_time=w.start,
                    end_time=w.end,
                    confidence=w.probability,
                    abs_start_sample=abs_start + int(w.start * SAMPLE_RATE),
                    abs_end_sample=abs_start + int(w.end * SAMPLE_RATE),
                ))

        if words:
            self._on_words(words)
