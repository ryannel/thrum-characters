"""Optional local diagnostics. Default to offline integrity checks."""
import argparse
from hashlib import file_digest, sha1
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE / "models.json").read_bytes())
BANK = HERE.parents[1] / ".cache/body83/models"


def matches(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    if "gitBlob" in entry:
        raw = path.read_bytes()
        return sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == entry["gitBlob"]
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest() == entry["sha256"]


def verified(model, download=False):
    data = MODELS[model]
    base = BANK / model
    for name, spec in data["files"].items():
        path = base / name
        if not path.resolve().is_relative_to(base.resolve()):
            raise ValueError("Invalid model asset")
        if matches(path, spec):
            continue
        if not download or os.environ.get("THRUM_OFFLINE") == "1":
            raise ValueError(f"Missing or changed {path}. Restore the version in models.json")
        import subprocess
        url = f'https://huggingface.co/{data["repo"]}/resolve/{data["revision"]}/{name}'
        print("Downloading", name, spec["size"], flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".partial")
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--proto", "=https", "--connect-timeout", "30",
                        "--max-time", "1800", "--output", str(tmp), url], check=True)
        if not matches(tmp, spec):
            raise ValueError(f"Check downloaded file {name}")
        tmp.replace(path)
    return base


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    for model in MODELS:
        print(verified(model, args.download))
