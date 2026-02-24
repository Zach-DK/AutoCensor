import json
import os
from pathlib import Path

CONFIG_DIR = Path(os.environ.get("APPDATA", Path.home())) / "AutoCensor"
CONFIG_FILE = CONFIG_DIR / "config.json"

DEFAULTS = {
    "input_device": None,
    "delay_seconds": 1.2,
    "model_size": "small.en",
    "censor_words": [],
    "censor_mode": "silence",  # silence | beep
    "confidence_threshold": 0.5,
    "word_padding_ms": 50,
    "dictation_visible": True,
}


def load() -> dict:
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, "r") as f:
                saved = json.load(f)
            merged = {**DEFAULTS, **saved}
            if merged.get("censor_mode") == "noise":
                merged["censor_mode"] = "silence"
            return merged
        except (json.JSONDecodeError, OSError):
            pass
    return dict(DEFAULTS)


def save(cfg: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)
