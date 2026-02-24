# AutoCensor

Real-time voice censor: mic → delay buffer → STT → mute/beep bad words → output to **VB-Audio Cable**. Other apps (Discord, OBS) use CABLE as the mic.

**Requires:** Windows, [VB-Audio Cable](https://vb-audio.com/Cable/). Optional: NVIDIA GPU (CUDA).

**Download:** [Releases](https://github.com/Zach-DK/AutoCensor/releases) — extract zip, run `AutoCensor.exe`. First run downloads the Whisper model (~50–150 MB).

**From source:** `pip install -r requirements.txt` then `python main.py`

**Build exe:** `pip install pyinstaller` then `python build_exe.py` — run `dist\AutoCensor\AutoCensor.exe`
