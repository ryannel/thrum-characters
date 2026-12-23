"""Fetch the signed macOS arm64 Godot editor for this local portability probe."""

from pathlib import Path
import hashlib
import shutil
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/engine95"
FILE = "Godot_v4.8-stable_macos.arm64.zip"
URL = "https://github.com/godotengine/godot-builds/releases/download/4.8-stable/" + FILE
SHA256 = "dfeed8673bc0795672fd895cec7ec0b0a7fe11185b1bff75cfe9883af6f1868a"


def checked(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Unexpected digest of {path}")


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    file = CACHE / FILE
    if not file.exists():
        temp = file.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=90) as r, temp.open("wb") as f:
            shutil.copyfileobj(r, f)
        checked(temp)
        temp.replace(file)
    checked(file)
    app = CACHE / "Godot.app"
    if not app.exists():
        subprocess.run(["ditto", "-x", "-k", file, CACHE], check=True)
    subprocess.run(["codesign", "--verify", "--deep", "--strict", app], check=True)
    subprocess.run([app / "Contents/MacOS/Godot", "--version"], check=True)
