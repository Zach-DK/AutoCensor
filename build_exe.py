#!/usr/bin/env python3
"""Build AutoCensor as a standalone executable (Windows/macOS).

Requires: pip install pyinstaller
Then: python build_exe.py

Output: dist/AutoCensor/ folder containing AutoCensor.exe (or AutoCensor on macOS)
        and all dependencies. Run the exe from that folder (or copy the whole folder).

Config (censor word list, etc.) is never included in the build; the app uses
%APPDATA%/AutoCensor/config.json at runtime. The build script also removes any
config/crash files from dist/ so the folder is clean for distribution.

Note: First run of the app will download the Whisper model (~50-150 MB) to
      %APPDATA%\\cache\\huggingface (Windows) or ~/.cache/huggingface (macOS).
"""
import os
import subprocess
import sys

# User data files to remove from dist so the build never ships your word list or logs
DIST_USER_FILES = ("config.json", "crash.log")

def main():
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--clean",
        "--noconfirm",
        "AutoCensor.spec",
    ]
    subprocess.check_call(cmd)

    # Ensure no local config/word list or crash log ends up in the dist folder
    dist_dir = os.path.join("dist", "AutoCensor")
    if os.path.isdir(dist_dir):
        for name in DIST_USER_FILES:
            path = os.path.join(dist_dir, name)
            if os.path.isfile(path):
                os.remove(path)

    print("\nDone. Run the exe from the DIST folder (not build/):")
    print("  dist\\AutoCensor\\AutoCensor.exe")
    print("(Copy the whole dist\\AutoCensor folder to distribute.)")

if __name__ == "__main__":
    main()
