"""Opt-in provisioning only. No account or portrait data is sent."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests, hashlib, json, os

ROOT = Path(__file__).resolve().parents[2] / ".cache/light87"
PINS = {
    "appearance": "e7280a0a0fc5a0df0b36050882b3d8b77da22fd9",
    "lighting": "08c3930bb641abf786ba44ce92547507ebefbc16",
}


def fetch(row):
    task, key, digest = row
    dest = ROOT / task / key
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        url = f"https://huggingface.co/prs-eth/marigold-iid-{task}-v1-1/resolve/{PINS[task]}/{key}"
        tmp = dest.with_suffix(dest.suffix + ".part")
        import subprocess

        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "1200",
                url,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        with tmp.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if digest and digest != actual:
            raise ValueError(key)
        tmp.replace(dest)
    with dest.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if digest and digest != actual:
        raise ValueError(key)
    print(task, key, dest.stat().st_size, flush=True)
    return task, key, actual


if __name__ == "__main__":
    if os.getenv("THRUM_OFFLINE") == "1":
        raise RuntimeError("Model provisioning requires network")
    rows = []
    for task, rev in PINS.items():
        url = f"https://huggingface.co/api/models/prs-eth/marigold-iid-{task}-v1-1/revision/{rev}?blobs=true"
        data = requests.get(url, timeout=25).json()
        assert data["sha"] == rev
        for item in data["siblings"]:
            k = item["rfilename"]
            if (
                k.endswith((".fp16.safetensors", ".json", ".txt"))
                and ".." not in k
                and not k.startswith("/")
            ):
                rows.append((task, k, item.get("lfs", {}).get("sha256")))
    with ThreadPoolExecutor(max_workers=4) as pool:
        report = list(pool.map(fetch, rows))
    (ROOT / "weights.json").write_text(json.dumps(report, indent=2))
