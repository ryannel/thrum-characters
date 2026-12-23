"""Fetch only the gated encoders and geometry, with explicit revision and integrity checks."""

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "240")
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, sys

CACHE = Path(__file__).resolve().parents[2] / ".cache/trellis91"
PINS = {
    "shape": ("microsoft/TRELLIS.2-4B", "af44b45f2e35a493886929c6d786e563ec68364d"),
    "dec": (
        "microsoft/TRELLIS-image-large",
        "25e0d31ffbebe4b5a97464dd851910efc3002d96",
    ),
    "dino": (
        "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "ea8dc2863c51be0a264bab82070e3e8836b02d51",
    ),
    "mask": ("briaai/RMBG-2.0", "6a88d6a65119856a743be87ec1e6bee6f08e1f93"),
}


def inventory():
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    for name, (size, oid) in manifest.items():
        folder, filename = name.split("/", 1)
        if folder not in PINS or ".." in filename or not filename[0].isalpha():
            raise ValueError(name)
        yield folder, filename, size, oid


def check(p):
    p = Path(p)
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    size, oid = manifest[str(p.relative_to(CACHE))]
    if p.stat().st_size != size:
        raise ValueError(p.name)
    with p.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if (
        digest
        if len(oid) == 64
        else hashlib.sha1(f"blob {size}\0".encode() + p.read_bytes()).hexdigest()
    ) != oid:
        raise ValueError(p.name)
    return digest


def get(row):
    from huggingface_hub import get_hf_file_metadata, hf_hub_url, hf_hub_download
    from urllib.parse import urlparse
    import subprocess

    folder, filename, size, oid = row
    repo, pin = PINS[folder]
    p = CACHE / folder / filename
    token = folder in ["mask", "dino"]
    if not p.exists() and size > 1_000_000:
        meta = get_hf_file_metadata(
            hf_hub_url(repo, filename, revision=pin), token=token
        )
        dest = urlparse(meta.location)
        if (
            dest.scheme != "https"
            or not dest.hostname.endswith((".hf.co", ".huggingface.co"))
            or any(c in meta.location for c in ('"', chr(10), chr(13), chr(92)))
        ):
            raise ValueError("Unexpected weight host")
        tmp = p.with_suffix(".part")
        p.parent.mkdir(parents=True, exist_ok=True)
        print(folder, filename, "streaming", size, flush=True)
        if not tmp.is_file() or tmp.stat().st_size != size:
            # Feed the transient signed URL only in memory. No auth headers are forwarded.
            proc = subprocess.run(
                [
                    "curl",
                    "--disable",
                    "--config",
                    "-",
                    "-fsL",
                    "--proto",
                    "=https",
                    "--retry",
                    "3",
                    "--max-time",
                    "3600",
                    "-o",
                    str(tmp),
                ],
                input=('url = "' + meta.location + '"' + chr(10)).encode(),
            )
            if proc.returncode:
                print(folder, filename, "curl", proc.returncode, flush=True)
                raise RuntimeError("Download failed")
        p = tmp
    elif not p.exists():
        p = Path(
            hf_hub_download(
                repo, filename, revision=pin, local_dir=str(CACHE / folder), token=token
            )
        )
    if p.stat().st_size != size:
        raise ValueError(filename)
    with p.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    check = (
        digest
        if len(oid) == 64
        else hashlib.sha1(f"blob {size}\0".encode() + p.read_bytes()).hexdigest()
    )
    if check != oid:
        raise ValueError(filename)
    if p.suffix == ".part":
        p = p.replace(CACHE / folder / filename)
    print(folder, filename, "verified", size, flush=True)
    return str(p.relative_to(CACHE)), digest


if __name__ == "__main__":
    if os.getenv("THRUM_OFFLINE") == "1":
        raise RuntimeError("Provisioning requires network access")
    try:
        rows = list(inventory())
        with ThreadPoolExecutor(max_workers=3) as pool:
            report = dict(
                pool.map(get, sorted(rows, key=lambda a: (a[0] == "shape", a[2])))
            )
        (CACHE / "hashes.json").write_text(json.dumps(report, indent=2))
    except Exception as e:
        print(type(e).__name__, "while fetching pinned files", flush=True)
        sys.exit(1)
