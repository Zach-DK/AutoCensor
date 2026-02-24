from __future__ import annotations

import threading
from typing import Callable

import numpy as np
import sounddevice as sd

# Pipeline runs at 48 kHz for output quality; Whisper gets 16 kHz via resampling
SAMPLE_RATE = 48_000
STT_SAMPLE_RATE = 16_000
CHANNELS = 1
DTYPE = np.float32


def list_devices() -> list[dict]:
    """Return all audio devices with their indices."""
    return [
        {"index": i, **d}
        for i, d in enumerate(sd.query_devices())
    ]


def find_vb_cable_output() -> int | None:
    """Find the VB-Cable Input playback device index (where we write TO)."""
    for i, d in enumerate(sd.query_devices()):
        if "cable" in d["name"].lower() and d["max_output_channels"] > 0:
            return i
    return None


def get_input_devices() -> list[tuple[int, str]]:
    """Return (index, name) pairs for all input devices, excluding VB-Cable."""
    results = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            name: str = d["name"]
            if "cable" in name.lower():
                continue
            results.append((i, name))
    return results


class RingBuffer:
    """Thread-safe ring buffer backed by a NumPy array.

    Stores `capacity` samples.  The write head advances as audio arrives.
    The read (output) head trails by `delay_samples`.  Regions can be muted
    in-place before the read head reaches them.
    """

    def __init__(self, capacity_seconds: float = 5.0, delay_seconds: float = 1.2):
        self.capacity = int(capacity_seconds * SAMPLE_RATE)
        self.delay_samples = int(delay_seconds * SAMPLE_RATE)
        self.buf = np.zeros(self.capacity, dtype=DTYPE)
        self.write_pos = 0   # absolute sample counter
        self._read_pos = 0   # absolute output read position
        self.lock = threading.Lock()

    def set_delay(self, delay_seconds: float) -> None:
        with self.lock:
            self.delay_samples = int(delay_seconds * SAMPLE_RATE)

    def write(self, data: np.ndarray) -> None:
        """Append samples from the microphone."""
        flat = data.flatten()
        n = len(flat)
        with self.lock:
            start = self.write_pos % self.capacity
            end = start + n
            if end <= self.capacity:
                self.buf[start:end] = flat
            else:
                first = self.capacity - start
                self.buf[start:] = flat[:first]
                self.buf[: n - first] = flat[first:]
            self.write_pos += n

    def read_delayed(self, n: int) -> np.ndarray:
        """Read `n` samples from the delayed read head.

        Uses a tracked read position that advances on each call, keeping
        it pinned to `delay_samples` behind the write head but never
        jumping backward.
        """
        with self.lock:
            target_pos = self.write_pos - self.delay_samples
            if target_pos < 0:
                return np.zeros(n, dtype=DTYPE)
            if self._read_pos == 0 or self._read_pos < target_pos - n:
                self._read_pos = target_pos
            start = self._read_pos % self.capacity
            end = start + n
            if end <= self.capacity:
                out = self.buf[start:end].copy()
            else:
                first = self.capacity - start
                out = np.concatenate([
                    self.buf[start:].copy(),
                    self.buf[: n - first].copy(),
                ])
            self._read_pos += n
        return out

    def read_window(self, window_seconds: float) -> tuple[np.ndarray, int]:
        """Read the last `window_seconds` of audio for STT.

        Returns (audio_array, absolute_start_sample) so callers can map
        word timestamps back to buffer positions.
        """
        window_samples = int(window_seconds * SAMPLE_RATE)
        with self.lock:
            abs_start = max(0, self.write_pos - window_samples)
            actual_len = self.write_pos - abs_start
            ring_start = abs_start % self.capacity
            ring_end = ring_start + actual_len
            if ring_end <= self.capacity:
                audio = self.buf[ring_start:ring_end].copy()
            else:
                first = self.capacity - ring_start
                audio = np.concatenate([
                    self.buf[ring_start:].copy(),
                    self.buf[: actual_len - first].copy(),
                ])
        return audio, abs_start

    def mute_region(self, abs_start: int, abs_end: int,
                    replacement: np.ndarray | None = None) -> None:
        """Zero out (or replace) a region of the buffer by absolute position.

        Only acts on samples still in the buffer.  Uses vectorized NumPy
        operations rather than a per-sample loop.
        """
        with self.lock:
            buf_oldest = max(0, self.write_pos - self.capacity)
            actual_start = max(abs_start, buf_oldest)
            actual_end = min(abs_end, self.write_pos)
            length = actual_end - actual_start
            if length <= 0:
                return

            indices = np.arange(actual_start, actual_end) % self.capacity
            if replacement is not None:
                rep_indices = np.arange(actual_start - abs_start,
                                        actual_start - abs_start + length) % len(replacement)
                self.buf[indices] = replacement[rep_indices]
            else:
                self.buf[indices] = 0.0


class AudioPipeline:
    """Manages mic capture → ring buffer → VB-Cable output."""

    def __init__(
        self,
        input_device: int,
        output_device: int,
        delay_seconds: float = 1.2,
        on_status: Callable[[str], None] | None = None,
    ):
        self.ring = RingBuffer(capacity_seconds=max(delay_seconds + 4, 6.0),
                               delay_seconds=delay_seconds)
        self.input_device = input_device
        self.output_device = output_device
        self._running = False
        self._on_status = on_status or (lambda s: None)
        self._on_output_chunk: Callable[[np.ndarray], None] | None = None
        self._read_pos = 0
        self._input_stream: sd.InputStream | None = None
        self._output_stream: sd.OutputStream | None = None

    def set_on_output_chunk(self, cb: Callable[[np.ndarray], None] | None) -> None:
        self._on_output_chunk = cb

    def _input_callback(self, indata: np.ndarray, frames: int,
                        time_info, status) -> None:
        if not self._running:
            return
        if status:
            self._on_status(f"Input: {status}")
        data = indata[:, 0] if indata.ndim > 1 else indata
        self.ring.write(data)

    def _output_callback(self, outdata: np.ndarray, frames: int,
                         time_info, status) -> None:
        if not self._running:
            outdata.fill(0)
            return
        if status:
            self._on_status(f"Output: {status}")
        chunk = self.ring.read_delayed(frames)
        if self._on_output_chunk is not None:
            self._on_output_chunk(chunk[:frames].copy())
        outdata[:, 0] = chunk[:frames]

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._input_stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            device=self.input_device,
            blocksize=1024,
            callback=self._input_callback,
        )
        self._output_stream = sd.OutputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            device=self.output_device,
            blocksize=1024,
            callback=self._output_callback,
        )
        self._input_stream.start()
        self._output_stream.start()
        self._on_status("Pipeline running")

    _orphaned_streams: list = []

    def stop(self) -> None:
        self._running = False
        if self._input_stream:
            AudioPipeline._orphaned_streams.append(self._input_stream)
        if self._output_stream:
            AudioPipeline._orphaned_streams.append(self._output_stream)
        self._input_stream = None
        self._output_stream = None
        self._on_status("Pipeline stopped")

    @property
    def running(self) -> bool:
        return self._running
