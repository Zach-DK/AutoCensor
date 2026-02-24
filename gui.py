from __future__ import annotations

import threading
import tkinter as tk

import customtkinter as ctk
import numpy as np
import sounddevice as sd

import config
from audio_pipeline import (
    AudioPipeline,
    SAMPLE_RATE,
    find_vb_cable_output,
    get_input_devices,
)
from censor import AnnotatedWord, CensorEngine
from stt_engine import STTEngine

ctk.set_appearance_mode("dark")

# Black + light green theme
BG_DARK = "#0d0d0d"
BG_FRAME = "#161616"
ACCENT = "#5dd95d"
ACCENT_HOVER = "#7eed7e"
TEXT = "#e5e5e5"
TEXT_DIM = "#9a9a9a"
DANGER = "#c94a4a"
DANGER_HOVER = "#e05c5c"


class AutoCensorApp(ctk.CTk):
    def __init__(self, cuda_available: bool = True):
        super().__init__(fg_color=BG_DARK)
        self.title("AutoCensor")
        self.geometry("520x820")
        self.minsize(400, 500)
        self.resizable(True, True)

        self._cuda = cuda_available
        self._cfg = config.load()
        self._pipeline: AudioPipeline | None = None
        self._stt: STTEngine | None = None
        self._censor: CensorEngine | None = None
        self._running = False

        self._last_displayed_sample = 0
        self._word_spans: dict[int, tuple[str, str]] = {}
        self._session_id = 0
        self._recording = False
        self._recorded_chunks: list[np.ndarray] = []
        self._recorded_audio: np.ndarray | None = None

        self._build_ui()
        self._load_config_into_ui()

    # ── UI construction ──────────────────────────────────────────────

    def _build_ui(self) -> None:
        pad = {"padx": 12, "pady": (6, 0)}

        # -- Device Selection --
        device_frame = ctk.CTkFrame(self, fg_color=BG_FRAME, border_width=0)
        device_frame.pack(fill="x", **pad)

        ctk.CTkLabel(device_frame, text="Microphone", text_color=TEXT,
                     font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=8, pady=(8, 0))
        self._input_devices = get_input_devices()
        device_names = [name for _, name in self._input_devices]
        self._mic_var = ctk.StringVar(value=device_names[0] if device_names else "")
        self._mic_menu = ctk.CTkOptionMenu(
            device_frame, variable=self._mic_var, values=device_names, width=460,
            fg_color=BG_FRAME, button_color=ACCENT, button_hover_color=ACCENT_HOVER,
            dropdown_fg_color=BG_FRAME, dropdown_hover_color=ACCENT,
        )
        self._mic_menu.pack(padx=8, pady=(4, 8))

        # -- Delay --
        delay_frame = ctk.CTkFrame(self, fg_color=BG_FRAME, border_width=0)
        delay_frame.pack(fill="x", **pad)

        self._delay_label = ctk.CTkLabel(
            delay_frame, text_color=TEXT,
            text=f"Buffer Delay: {self._cfg['delay_seconds']:.1f}s",
            font=ctk.CTkFont(weight="bold"),
        )
        self._delay_label.pack(anchor="w", padx=8, pady=(8, 0))
        self._delay_slider = ctk.CTkSlider(
            delay_frame, from_=0.4, to=3.0, number_of_steps=26,
            command=self._on_delay_change, width=460,
            progress_color=ACCENT, button_color=ACCENT, button_hover_color=ACCENT_HOVER,
        )
        self._delay_slider.set(self._cfg["delay_seconds"])
        self._delay_slider.pack(padx=8, pady=(4, 8))

        # -- STT Model --
        model_frame = ctk.CTkFrame(self, fg_color=BG_FRAME, border_width=0)
        model_frame.pack(fill="x", **pad)
        ctk.CTkLabel(model_frame, text="STT Model", text_color=TEXT,
                     font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=8, pady=(8, 0))
        MODEL_DISPLAY = ["Small (Fast)", "Balanced", "Accurate (Slow)"]
        MODEL_DISPLAY_TO_ID = {"Small (Fast)": "tiny.en", "Balanced": "base.en", "Accurate (Slow)": "small.en"}
        MODEL_ID_TO_DISPLAY = {"tiny.en": "Small (Fast)", "base.en": "Balanced", "small.en": "Accurate (Slow)"}
        saved_id = self._cfg.get("model_size") or "small.en"
        self._model_var = ctk.StringVar(value=MODEL_ID_TO_DISPLAY.get(saved_id, "Accurate (Slow)"))
        self._model_id_from_display = MODEL_DISPLAY_TO_ID
        self._model_menu = ctk.CTkOptionMenu(
            model_frame, variable=self._model_var, values=MODEL_DISPLAY,
            width=460,
            fg_color=BG_FRAME, button_color=ACCENT, button_hover_color=ACCENT_HOVER,
            dropdown_fg_color=BG_FRAME, dropdown_hover_color=ACCENT,
        )
        self._model_menu.pack(padx=8, pady=(4, 8))

        # -- Censor Mode --
        mode_frame = ctk.CTkFrame(self, fg_color=BG_FRAME, border_width=0)
        mode_frame.pack(fill="x", **pad)

        ctk.CTkLabel(mode_frame, text="Censor Mode", text_color=TEXT,
                     font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=8, pady=(8, 0))
        self._mode_var = ctk.StringVar(value=self._cfg["censor_mode"])
        mode_row = ctk.CTkFrame(mode_frame, fg_color="transparent")
        mode_row.pack(fill="x", padx=8, pady=(4, 8))
        for label, val in [("Silence", "silence"), ("Beep", "beep")]:
            ctk.CTkRadioButton(
                mode_row, text=label, variable=self._mode_var, value=val,
                fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color=TEXT,
            ).pack(side="left", padx=(0, 16))

        # -- Word List --
        word_frame = ctk.CTkFrame(self, fg_color=BG_FRAME, border_width=0)
        word_frame.pack(fill="x", expand=False, **pad)

        ctk.CTkLabel(word_frame, text="Censor Words", text_color=TEXT,
                     font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=8, pady=(8, 0))

        entry_row = ctk.CTkFrame(word_frame, fg_color="transparent")
        entry_row.pack(fill="x", padx=8, pady=(4, 0))
        self._word_entry = ctk.CTkEntry(
            entry_row, placeholder_text="Add a word...", width=360,
            fg_color=BG_DARK, border_color=ACCENT, text_color=TEXT,
        )
        self._word_entry.pack(side="left")
        self._word_entry.bind("<Return>", lambda e: self._add_word())
        ctk.CTkButton(
            entry_row, text="Add", width=80,
            fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color=BG_DARK,
            command=self._add_word,
        ).pack(side="left", padx=(8, 0))

        self._word_listbox = tk.Listbox(
            word_frame, height=6, bg=BG_DARK, fg=TEXT,
            selectbackground=ACCENT, selectforeground=BG_DARK,
            font=("Segoe UI", 11), borderwidth=0, highlightthickness=0,
        )
        self._word_listbox.pack(fill="x", padx=8, pady=(4, 4))

        btn_row = ctk.CTkFrame(word_frame, fg_color="transparent")
        btn_row.pack(fill="x", padx=8, pady=(0, 8))
        ctk.CTkButton(
            btn_row, text="Remove Selected", width=140,
            fg_color=DANGER, hover_color=DANGER_HOVER, text_color=TEXT,
            command=self._remove_word,
        ).pack(side="left")
        ctk.CTkButton(
            btn_row, text="Clear All", width=100,
            fg_color=TEXT_DIM, hover_color=ACCENT, text_color=TEXT,
            command=self._clear_words,
        ).pack(side="left", padx=(8, 0))

        # -- Start / Stop --
        self._toggle_btn = ctk.CTkButton(
            self, text="Start", height=44,
            font=ctk.CTkFont(size=16, weight="bold"),
            fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color=BG_DARK,
            command=self._toggle,
        )
        self._toggle_btn.pack(fill="x", padx=12, pady=(12, 6))

        # -- Record / Play sample --
        sample_frame = ctk.CTkFrame(self, fg_color="transparent")
        sample_frame.pack(fill="x", padx=12, pady=(0, 6))
        self._record_btn = ctk.CTkButton(
            sample_frame, text="Record sample", width=140,
            fg_color=TEXT_DIM, hover_color=ACCENT_HOVER, text_color=TEXT,
            command=self._toggle_record, state="disabled",
        )
        self._record_btn.pack(side="left")
        self._play_btn = ctk.CTkButton(
            sample_frame, text="Play sample", width=120,
            fg_color=TEXT_DIM, hover_color=ACCENT_HOVER, text_color=TEXT,
            command=self._play_sample, state="disabled",
        )
        self._play_btn.pack(side="left", padx=(8, 0))

        # -- Status Bar --
        status_frame = ctk.CTkFrame(self, fg_color=BG_FRAME, border_width=0)
        status_frame.pack(fill="x", padx=12, pady=(0, 12))

        self._status_label = ctk.CTkLabel(
            status_frame, text="Ready", anchor="w", text_color=TEXT_DIM,
            font=ctk.CTkFont(size=12),
        )
        self._status_label.pack(side="left", padx=8, pady=6)

        self._latency_label = ctk.CTkLabel(
            status_frame, text="", anchor="e", text_color=TEXT_DIM,
            font=ctk.CTkFont(size=12),
        )
        self._latency_label.pack(side="right", padx=8, pady=6)

        # -- Dictation History (togglable) --
        self._dictation_visible_var = ctk.BooleanVar(
            value=self._cfg.get("dictation_visible", True)
        )
        dict_header = ctk.CTkFrame(self, fg_color="transparent")
        dict_header.pack(fill="x", padx=12, pady=(6, 0))
        ctk.CTkCheckBox(
            dict_header, text="Show dictation history",
            variable=self._dictation_visible_var,
            fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color=TEXT,
            command=self._toggle_dictation,
        ).pack(anchor="w")

        self._dict_frame = ctk.CTkFrame(self, fg_color=BG_FRAME, border_width=0)
        self._dict_frame.pack(fill="both", expand=True, padx=12, pady=(4, 12))

        ctk.CTkLabel(self._dict_frame, text="Dictation History", text_color=TEXT,
                     font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=8, pady=(8, 0))

        self._dictation_text = tk.Text(
            self._dict_frame, height=8, bg=BG_DARK, fg=TEXT,
            font=("Segoe UI", 11), wrap="word",
            borderwidth=0, highlightthickness=0,
            insertbackground=ACCENT, state="disabled",
        )
        self._dictation_text.tag_configure("censored", foreground=DANGER,
                                           font=("Segoe UI", 11, "bold"))
        self._dictation_text.pack(fill="both", expand=True, padx=8, pady=(4, 8))

        if not self._dictation_visible_var.get():
            self._dict_frame.pack_forget()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── Config ───────────────────────────────────────────────────────

    def _load_config_into_ui(self) -> None:
        for w in self._cfg.get("censor_words", []):
            self._word_listbox.insert(tk.END, w)

        saved_dev = self._cfg.get("input_device")
        if saved_dev is not None:
            for _, name in self._input_devices:
                if name == saved_dev:
                    self._mic_var.set(name)
                    break

    def _save_config(self) -> None:
        self._cfg["input_device"] = self._mic_var.get()
        self._cfg["delay_seconds"] = round(self._delay_slider.get(), 2)
        self._cfg["model_size"] = self._model_id_from_display.get(self._model_var.get(), "small.en")
        self._cfg["censor_mode"] = self._mode_var.get()
        self._cfg["censor_words"] = list(self._word_listbox.get(0, tk.END))
        self._cfg["dictation_visible"] = self._dictation_visible_var.get()
        config.save(self._cfg)

    def _toggle_dictation(self) -> None:
        if self._dictation_visible_var.get():
            self._dict_frame.pack(fill="both", expand=True, padx=12, pady=(4, 12))
        else:
            self._dict_frame.pack_forget()

    # ── Word list actions ────────────────────────────────────────────

    def _add_word(self) -> None:
        word = self._word_entry.get().strip()
        if not word:
            return
        existing = list(self._word_listbox.get(0, tk.END))
        if word.lower() not in [w.lower() for w in existing]:
            self._word_listbox.insert(tk.END, word.lower())
        self._word_entry.delete(0, tk.END)
        if self._censor:
            self._censor.set_words(list(self._word_listbox.get(0, tk.END)))

    def _remove_word(self) -> None:
        sel = self._word_listbox.curselection()
        if sel:
            self._word_listbox.delete(sel[0])
            if self._censor:
                self._censor.set_words(list(self._word_listbox.get(0, tk.END)))

    def _clear_words(self) -> None:
        self._word_listbox.delete(0, tk.END)
        if self._censor:
            self._censor.set_words([])

    # ── Delay slider ─────────────────────────────────────────────────

    def _on_delay_change(self, val: float) -> None:
        self._delay_label.configure(text=f"Buffer Delay: {val:.1f}s")
        if self._pipeline and self._pipeline.running:
            self._pipeline.ring.set_delay(val)

    # ── Start / Stop ─────────────────────────────────────────────────

    def _toggle(self) -> None:
        if self._running:
            self._stop_pipeline()
        else:
            self._start_pipeline()

    def _start_pipeline(self) -> None:
        self._save_config()

        mic_name = self._mic_var.get()
        mic_idx = None
        for idx, name in self._input_devices:
            if name == mic_name:
                mic_idx = idx
                break
        if mic_idx is None:
            self._set_status("No microphone selected")
            return

        vb_idx = find_vb_cable_output()
        if vb_idx is None:
            self._set_status("VB-Cable not found")
            return

        delay = self._delay_slider.get()
        words = list(self._word_listbox.get(0, tk.END))

        if not words:
            self._set_status("Add at least one censor word first")
            return

        self._last_displayed_sample = 0
        self._word_spans.clear()
        self._session_id += 1
        current_session = self._session_id

        self._dictation_text.configure(state="normal")
        self._dictation_text.delete("1.0", "end")
        self._dictation_text.configure(state="disabled")

        self._set_status("Starting...")
        self._set_controls_enabled(False)

        def do_start():
            try:
                if current_session != self._session_id:
                    return
                self._pipeline = AudioPipeline(
                    input_device=mic_idx,
                    output_device=vb_idx,
                    delay_seconds=delay,
                    on_status=lambda s: self.after(0, self._set_status, s),
                )

                self._censor = CensorEngine(
                    ring=self._pipeline.ring,
                    censor_words=words,
                    mode=self._mode_var.get(),
                    confidence_threshold=self._cfg["confidence_threshold"],
                    padding_ms=self._cfg["word_padding_ms"],
                    on_result=lambda aw: self.after(
                        0, lambda a=aw, s=current_session: self._on_stt_result(a, s)
                    ),
                )

                self._stt = STTEngine(
                    model_size=self._model_id_from_display.get(self._model_var.get(), "small.en"),
                    use_cuda=self._cuda,
                    on_words=self._censor.process_words,
                    on_status=lambda s: self.after(0, self._set_status, s),
                )
                self._stt.load_model()

                self._pipeline.start()
                self._stt.start(self._pipeline.ring)

                if current_session != self._session_id:
                    self._pipeline.stop()
                    return
                self._running = True
                self.after(0, self._on_started)
            except Exception as e:
                self.after(0, self._set_status, f"Error: {e}")
                self.after(0, self._set_controls_enabled, True)

        threading.Thread(target=do_start, daemon=True).start()

    def _on_started(self) -> None:
        if not self.winfo_exists() or not self._running:
            return
        self._toggle_btn.configure(text="Stop", fg_color=DANGER, hover_color=DANGER_HOVER,
                                   text_color=TEXT)
        self._set_status("Active — censoring enabled")
        self._set_controls_enabled(False)
        self._record_btn.configure(state="normal")
        self._update_play_btn_state()
        self._update_latency()

    def _stop_pipeline(self) -> None:
        if self._recording:
            self._stop_recording()
        self._running = False
        stt, pipeline = self._stt, self._pipeline
        self._session_id += 1

        if self._stt is stt:
            self._stt = None
        if self._pipeline is pipeline:
            self._pipeline = None

        self._set_status("Stopping...")
        self._toggle_btn.configure(state="disabled")

        def do_stop():
            try:
                if stt:
                    stt._ring = None
                if pipeline:
                    pipeline.stop()
            except Exception as e:
                if self.winfo_exists():
                    self._set_status(f"Stop error: {e}")

            if not self.winfo_exists():
                return
            self._toggle_btn.configure(
                text="Start", state="normal",
                fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color=BG_DARK,
            )
            self._set_status("Stopped")
            self._set_controls_enabled(True)
            self._record_btn.configure(state="disabled")
            self._update_play_btn_state()
            self._latency_label.configure(text="")

        self.after(100, do_stop)

    # ── Status helpers ───────────────────────────────────────────────

    def _set_status(self, text: str) -> None:
        if not self.winfo_exists():
            return
        self._status_label.configure(text=text)

    def _set_controls_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        self._mic_menu.configure(state=state)
        self._delay_slider.configure(state=state)

        def _recurse(widget):
            for w in widget.winfo_children():
                if isinstance(w, (ctk.CTkRadioButton, ctk.CTkOptionMenu)):
                    w.configure(state=state)
                _recurse(w)

        _recurse(self)
        self._update_play_btn_state()

    def _record_chunk(self, chunk: np.ndarray) -> None:
        self._recorded_chunks.append(chunk)

    def _toggle_record(self) -> None:
        if self._recording:
            self._stop_recording()
        else:
            self._recorded_chunks.clear()
            self._recording = True
            if self._pipeline:
                self._pipeline.set_on_output_chunk(self._record_chunk)
            self._record_btn.configure(text="Stop recording", fg_color=DANGER, hover_color=DANGER_HOVER)
            self._set_status("Recording censored output...")

    def _stop_recording(self) -> None:
        if not self._recording:
            return
        self._recording = False
        if self._pipeline:
            self._pipeline.set_on_output_chunk(None)
        if self._recorded_chunks:
            self._recorded_audio = np.concatenate(self._recorded_chunks)
        else:
            self._recorded_audio = None
        self._recorded_chunks.clear()
        self._record_btn.configure(text="Record sample", fg_color=TEXT_DIM, hover_color=ACCENT_HOVER)
        self._update_play_btn_state()
        if self._recorded_audio is not None:
            self._set_status("Sample recorded")
        else:
            self._set_status("Active — censoring enabled")

    def _update_play_btn_state(self) -> None:
        if self._recorded_audio is not None:
            self._play_btn.configure(state="normal")
        else:
            self._play_btn.configure(state="disabled")

    def _play_sample(self) -> None:
        if self._recorded_audio is None:
            return
        self._play_btn.configure(state="disabled")

        def do_play():
            try:
                sd.play(self._recorded_audio, SAMPLE_RATE)
                sd.wait()
            finally:
                if self.winfo_exists():
                    self.after(0, self._update_play_btn_state)

        threading.Thread(target=do_play, daemon=True).start()

    def _on_stt_result(self, words: list[AnnotatedWord], session_id: int) -> None:
        """Append newly-recognized words to the dictation history.

        Deduplicates across overlapping STT windows. When a later batch
        reports a word we already displayed as censored=True, we update
        that word's color to red. Ignores callbacks from previous sessions.
        """
        if session_id != self._session_id or not self.winfo_exists():
            return
        try:
            self._dictation_text.configure(state="normal")

            for aw in words:
                if aw.abs_start_sample <= self._last_displayed_sample:
                    if aw.censored and aw.abs_start_sample in self._word_spans:
                        start_idx, end_idx = self._word_spans[aw.abs_start_sample]
                        self._dictation_text.tag_add("censored", start_idx, end_idx)
                else:
                    start_idx = self._dictation_text.index("end")
                    display_word = aw.word
                    show_censored = aw.censored
                    if "*" in display_word:
                        display_word = "[censored]"
                        show_censored = True
                    tag = "censored" if show_censored else ""
                    self._dictation_text.insert("end", display_word + " ", tag or ())
                    end_idx = self._dictation_text.index("end")
                    self._word_spans[aw.abs_start_sample] = (start_idx, end_idx)
                    self._last_displayed_sample = aw.abs_start_sample

            self._dictation_text.see("end")
            self._dictation_text.configure(state="disabled")

            if len(self._word_spans) > 5000:
                cutoff = self._last_displayed_sample - 80_000
                self._word_spans = {k: v for k, v in self._word_spans.items() if k > cutoff}
        except Exception as e:
            self._dictation_text.configure(state="disabled")
            self._set_status(f"Display error: {e}")

    def _update_latency(self) -> None:
        if not self.winfo_exists() or not self._running:
            return
        if self._stt:
            ms = self._stt.last_process_time * 1000
            self._latency_label.configure(text=f"STT: {ms:.0f}ms")
        self.after(1000, self._update_latency)

    # ── Cleanup ──────────────────────────────────────────────────────

    def _on_close(self) -> None:
        self._save_config()
        if self._running:
            self._stop_pipeline()
        self.destroy()
