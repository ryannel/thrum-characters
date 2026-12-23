"""Fetch only the uncoupled parametric comparison. No inference and no account."""

from pathlib import Path
import hashlib, json, requests, subprocess, os
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/marcus89"
REPO = "luh0502/MARCUS-Avatar"
REV = "1f16073d32a221b81146d8e8190b2a5d1b7f933f"
CODE = "e84b60e6666eb2161227fed46ff3f47cecb832e7"
NEEDED = [
    "assets/topo/hifi3dpp_model_info.mat",
    "assets/topo/similarity_Lm3D_all.mat",
    "ckpts/deep3d_model/epoch_latest.pth",
    "assets/topo/minor_valid_front_mask_v3.png",
    "assets/topo/unwrap_1024_info.mat",
    "assets/topo/unwrap_1024_info_mask.png",
]


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(item):
    key = item["rfilename"]
    if key not in NEEDED:
        raise ValueError(key)
    dest = CACHE / key
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    if not dest.is_file():
        url = f"https://huggingface.co/{REPO}/resolve/{REV}/{key}"
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "420", url, "-o", str(tmp)],
            check=True,
        )
    local = dest if dest.is_file() else tmp
    digest = sha(local)
    if "lfs" in item and digest != item["lfs"]["sha256"]:
        raise ValueError(key)
    if "lfs" not in item:
        blob = (
            b"blob " + str(local.stat().st_size).encode() + b"\0" + local.read_bytes()
        )
        if hashlib.sha1(blob).hexdigest() != item["blobId"]:
            raise ValueError(key)
    if local == tmp:
        tmp.replace(dest)
    print(key, dest.stat().st_size, flush=True)
    return key, digest


if __name__ == "__main__":
    if os.getenv("THRUM_OFFLINE") == "1":
        raise RuntimeError("Model provisioning requires network")
    CACHE.mkdir(exist_ok=True, parents=True)
    meta = requests.get(
        f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true",
        timeout=30,
    )
    meta.raise_for_status()
    files = {i["rfilename"]: i for i in meta.json()["siblings"]}
    with ThreadPoolExecutor(4) as pool:
        hashes = dict(pool.map(fetch, [files[k] for k in NEEDED]))
    (CACHE / "inputs.json").write_text(json.dumps(hashes, indent=2))
