"""Private offline single-image measurements, separate from the rig and fitting code."""

from pathlib import Path
import hashlib, sys, time, json, os

os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
import cv2, torch

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/shape85"
sys.path[:0] = [str(CACHE / "MoGe"), str(CACHE / "utils")]
HASH = {
    "2": "280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01",
    "3": "9b41b7b9f65ad80aab7ad686f5e9cc0d1fd33f1964022618dfbcd52fc1fb7925",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def infer(version, names):
    torch.set_num_threads(6)
    weights = CACHE / f"moge{version}.pt"
    if digest(weights) != HASH[version]:
        raise ValueError("Weight mismatch")
    if version == "3":
        from sparse_cpu import install

        install()
        from moge.model.v3 import MoGeModel
    else:
        from moge.model.v2 import MoGeModel
    model = MoGeModel.from_pretrained(weights).eval()
    for name in names:
        start = time.monotonic()
        src = ROOT / "sources" / name / "front.png"
        folder = CACHE / name
        folder.mkdir(exist_ok=True)
        dst = folder / f"moge{version}.npz"
        meta = dict(input=digest(src), weights=HASH[version], tokens=1600, side=896)
        if dst.exists():
            if json.loads(str(np.load(dst)["meta"])) != meta:
                raise ValueError("Changed observation")
            continue
        rgb = cv2.cvtColor(cv2.imread(str(src)), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        rgb = cv2.resize(rgb, (896, round(h * 896 / w)), interpolation=cv2.INTER_AREA)
        x = torch.tensor(rgb, dtype=torch.float32).permute(2, 0, 1) / 255
        data = model.infer(x, num_tokens=1600, apply_mask=False, use_fp16=False)
        tmp = dst.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            **{k: v.cpu().numpy() for k, v in data.items()},
            meta=json.dumps(meta),
            seconds=time.monotonic() - start,
        )
        tmp.replace(dst)
        print(name, round(time.monotonic() - start, 2), data["intrinsics"], flush=True)


if __name__ == "__main__":
    infer(sys.argv[1], sys.argv[2:])
