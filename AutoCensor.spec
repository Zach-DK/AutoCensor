# PyInstaller spec for AutoCensor
# Run: pip install pyinstaller && pyinstaller AutoCensor.spec
# Output: dist/AutoCensor/ (folder with AutoCensor.exe + deps)
# First run will download the Whisper model (~50–150 MB) to cache.
#
# Config (censor words, device, etc.) is never bundled; it is loaded from
# %APPDATA%/AutoCensor/config.json at runtime. The build excludes any local
# config or word list files.

import os
import faster_whisper

block_cipher = None

# faster_whisper VAD needs this ONNX file at runtime (NO_SUCHFILE otherwise)
_fw_assets = os.path.join(os.path.dirname(faster_whisper.__file__), 'assets')
_fw_onnx = os.path.join(_fw_assets, 'silero_vad_v6.onnx')
datas_faster_whisper = [(_fw_onnx, 'faster_whisper/assets')] if os.path.isfile(_fw_onnx) else []

# Hidden imports for runtime discovery
hidden_imports = [
    'customtkinter',
    'sounddevice',
    'numpy',
    'scipy.signal',
    'scipy.signal.resample_poly',
    'faster_whisper',
    'ctranslate2',
    'huggingface_hub',
    'tokenizers',
    'av',
    'PIL',
    'PIL._tkinter_finder',
]

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=datas_faster_whisper,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['matplotlib', 'pandas', 'pytest', 'IPython', 'jupyter'],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='AutoCensor',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # No console window on Windows
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='AutoCensor',
)
