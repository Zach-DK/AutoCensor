import os
import sys
import subprocess
import threading
import traceback
import faulthandler
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
import platform
import webbrowser
import tkinter as tk
from tkinter import messagebox

LOG_DIR = Path(os.environ.get("APPDATA", Path.home())) / "AutoCensor"
LOG_FILE = LOG_DIR / "crash.log"

LOG_DIR.mkdir(parents=True, exist_ok=True)
_faulthandler_file = open(LOG_FILE, "a")
faulthandler.enable(file=_faulthandler_file, all_threads=True)

try:
    _faulthandler_file.write(
        f"\n{'='*60}\nSession started {datetime.now().isoformat()}\n"
        f"Python {sys.version}\nPlatform {platform.platform()}\n{'='*60}\n"
    )
    _faulthandler_file.flush()
except Exception:
    pass


def _crash_header() -> str:
    return (
        f"\n--- Python exception {datetime.now().isoformat()} ---\n"
        f"Python {sys.version}\nPlatform {platform.platform()}\n"
    )


def _log_crash(exc_type, exc_value, exc_tb):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(LOG_FILE, "a") as f:
            f.write(_crash_header())
            f.write("".join(traceback.format_exception(exc_type, exc_value, exc_tb)))
            f.write("\n")
            f.flush()
    except Exception:
        pass
    sys.__excepthook__(exc_type, exc_value, exc_tb)
    try:
        root = tk.Tk()
        root.withdraw()
        tb_lines = traceback.format_exception(exc_type, exc_value, exc_tb)
        summary = "".join(tb_lines[-5:]) if len(tb_lines) >= 5 else "".join(tb_lines)
        messagebox.showerror(
            "AutoCensor Crashed",
            f"Error saved to:\n{LOG_FILE}\n\n{exc_type.__name__}: {exc_value}\n\n"
            f"Last lines of traceback:\n{summary.strip()}",
        )
    except Exception:
        pass


sys.excepthook = _log_crash


def _log_thread_crash(args):
    _log_crash(args.exc_type, args.exc_value, args.exc_tb)


threading.excepthook = _log_thread_crash

REQUIRED_PACKAGES = {
    "faster_whisper": "faster-whisper",
    "sounddevice": "sounddevice",
    "numpy": "numpy",
    "scipy": "scipy",
    "customtkinter": "customtkinter",
}

VB_CABLE_URL = "https://vb-audio.com/Cable/"


def check_and_install_packages() -> bool:
    missing = []
    for module, pip_name in REQUIRED_PACKAGES.items():
        try:
            __import__(module)
        except ImportError:
            missing.append(pip_name)

    if not missing:
        return True

    msg = (
        "The following packages are required but not installed:\n\n"
        + "\n".join(f"  - {p}" for p in missing)
        + "\n\nInstall them now?"
    )
    root = tk.Tk()
    root.withdraw()
    if not messagebox.askyesno("AutoCensor - Missing Dependencies", msg):
        messagebox.showinfo("AutoCensor", "Cannot run without dependencies. Exiting.")
        root.destroy()
        return False
    root.destroy()

    subprocess.check_call(
        [sys.executable, "-m", "pip", "install"] + missing,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return True


def check_vb_cable() -> bool:
    import sounddevice as sd

    devices = sd.query_devices()
    for d in devices:
        if "cable" in d["name"].lower() and d["max_input_channels"] > 0:
            return True
    return False


def check_cuda() -> bool:
    try:
        import ctranslate2
        types = ctranslate2.get_supported_compute_types("cuda")
        return len(types) > 0
    except Exception:
        pass
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def main() -> None:
    # When packaged (PyInstaller), deps are bundled; skip install check
    if not getattr(sys, "frozen", False) and not check_and_install_packages():
        sys.exit(1)

    if not check_vb_cable():
        root = tk.Tk()
        root.withdraw()
        result = messagebox.askyesno(
            "AutoCensor - VB-Audio Cable Not Found",
            "VB-Audio Virtual Cable is required but was not detected.\n\n"
            "This free driver creates a virtual microphone that apps like\n"
            "Discord and OBS can use as an input device.\n\n"
            "Open the download page now?",
        )
        if result:
            webbrowser.open(VB_CABLE_URL)
        messagebox.showinfo(
            "AutoCensor",
            "Install VB-Audio Cable, then restart AutoCensor.",
        )
        root.destroy()
        sys.exit(0)

    cuda_available = check_cuda()
    if not cuda_available:
        root = tk.Tk()
        root.withdraw()
        messagebox.showwarning(
            "AutoCensor - No CUDA GPU Detected",
            "No NVIDIA GPU with CUDA was detected.\n\n"
            "AutoCensor will run on CPU, but latency will be higher.\n"
            "A delay of 2+ seconds is recommended on CPU.",
        )
        root.destroy()

    from gui import AutoCensorApp
    app = AutoCensorApp(cuda_available=cuda_available)
    app.mainloop()


if __name__ == "__main__":
    main()
