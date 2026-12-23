"""Fetch only the published Kokoro ONNX and two demo voice vectors."""

from pathlib import Path
import os, hashlib, subprocess

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/speech92"
MODEL = "monolithdm/kokoro-82m-kora/resolve/802f2a899468b1cd9a3cd3fa1cb8d743ba3e00d7/"
VOICES = "onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/"
ITEMS = [
    (MODEL, "tokenizer.json", "4280f55fc1c32211bc9bb4d55545759a00054ecd"),
    (
        VOICES,
        "voices/af_heart.bin",
        "d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b",
    ),
    (
        VOICES,
        "voices/am_michael.bin",
        "1d1f21dd8da39c30705cd4c75d039d265e9bc4a2a93ed09bc9e1b1225eb95ba1",
    ),
    (
        MODEL,
        "onnx/model_quantized.onnx",
        "5696e2ba737f04300866d22d15b7f5aab05125195df58437b934b18f1765885a",
    ),
]


def verify(fetch=False):
    for base, key, expect in ITEMS:
        path = CACHE / Path(key).name
        if not path.exists() and fetch:
            if os.environ.get("THRUM_OFFLINE") == "1":
                raise RuntimeError("Network disabled")
            CACHE.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "curl",
                    "--disable",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--max-time",
                    "600",
                    "-o",
                    str(path.with_suffix(".part")),
                    "https://huggingface.co/" + base + key,
                ],
                check=True,
            )
        src = path if path.exists() else path.with_suffix(".part")
        with src.open("rb") as f:
            actual = (
                hashlib.file_digest(f, "sha256").hexdigest()
                if len(expect) == 64
                else hashlib.sha1(
                    f"blob {src.stat().st_size}\0".encode() + f.read()
                ).hexdigest()
            )
        if actual != expect:
            raise ValueError(key)
        if src != path:
            src.replace(path)


if __name__ == "__main__":
    verify(fetch=True)
