from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

from audio_pipeline import RingBuffer, SAMPLE_RATE
from stt_engine import RecognizedWord


@dataclass
class AnnotatedWord:
    word: str
    censored: bool
    abs_start_sample: int


def _censor_forms(word: str) -> set[str]:
    """Return word plus -ing and -s forms for censor matching."""
    w = word.strip().lower()
    if not w:
        return set()
    forms = {w, w + "ing", w + "s"}
    if w.endswith("e"):
        forms.add(w[:-1] + "ing")
    return forms


def generate_beep(duration_samples: int, freq: float = 1000.0) -> np.ndarray:
    """Generate a sine-wave beep tone at `freq` Hz."""
    t = np.arange(duration_samples, dtype=np.float32) / SAMPLE_RATE
    return (np.sin(2 * math.pi * freq * t) * 0.5).astype(np.float32)


class CensorEngine:
    """Matches recognized words against a censor list and mutes them."""

    def __init__(
        self,
        ring: RingBuffer,
        censor_words: list[str] | None = None,
        mode: str = "silence",
        confidence_threshold: float = 0.5,
        padding_ms: float = 50.0,
        on_result: Callable[[list[AnnotatedWord]], None] | None = None,
    ):
        self.ring = ring
        self._words: set[str] = set()
        if censor_words:
            for w in censor_words:
                self._words |= _censor_forms(w)
        self.mode = mode
        self.confidence_threshold = confidence_threshold
        self.padding_samples = int(padding_ms / 1000 * SAMPLE_RATE)
        self._on_result = on_result or (lambda w: None)
        self._already_muted: set[int] = set()

    def set_words(self, words: list[str]) -> None:
        self._words = set()
        for w in words:
            self._words |= _censor_forms(w)

    def set_mode(self, mode: str) -> None:
        self.mode = mode

    def process_words(self, recognized: list[RecognizedWord]) -> None:
        """Check recognized words against the censor list and mute matches.

        Emits an AnnotatedWord list (with censored flag) for every batch.
        """
        annotated: list[AnnotatedWord] = []
        for rw in recognized:
            stripped = re.sub(r"[^\w]", "", rw.word).lower()
            has_asterisk = "*" in rw.word
            is_censor_target = stripped in self._words or has_asterisk
            already_handled = rw.abs_start_sample in self._already_muted
            low_confidence = rw.confidence < self.confidence_threshold

            did_censor = False
            if is_censor_target and not already_handled and not low_confidence:
                self._mute_word(rw)
                self._already_muted.add(rw.abs_start_sample)
                did_censor = True

            if rw.confidence >= self.confidence_threshold:
                annotated.append(AnnotatedWord(
                    word=rw.word,
                    censored=did_censor,
                    abs_start_sample=rw.abs_start_sample,
                ))

        if annotated:
            self._on_result(annotated)

        self._prune_muted_set()

    def _mute_word(self, rw: RecognizedWord) -> None:
        start = rw.abs_start_sample - self.padding_samples
        end = rw.abs_end_sample + self.padding_samples

        duration = end - start
        if self.mode == "beep":
            replacement = generate_beep(duration)
        else:
            replacement = None

        self.ring.mute_region(start, end, replacement)

    def _prune_muted_set(self) -> None:
        """Drop entries that are far behind the buffer to prevent unbounded growth."""
        if len(self._already_muted) > 10_000:
            cutoff = self.ring.write_pos - self.ring.capacity
            self._already_muted = {
                s for s in self._already_muted if s > cutoff
            }
