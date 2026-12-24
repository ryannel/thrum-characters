"""Private, immutable, local by default. Names are relative to one project."""

import hashlib
import json
from pathlib import Path
import re
import sys
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = HERE.parent / "83-body"
STORE = ROOT / ".cache/take100"
RUNS = STORE / "runs"
REVIEW = STORE / "review"
LEASE = STORE / "lease"
sys.path.insert(0, str(PARENT))


def valid(k):
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,49}", k):
        raise ValueError(k)
    return k


def read(f):
    return json.loads(Path(f).read_bytes())


def encode(d):
    return (json.dumps(d, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()


def digest(f):
    with open(f, "rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def exact(f, b):
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists():
        if f.read_bytes() != b:
            raise FileExistsError(f)
    else:
        with f.open("xb") as h:
            h.write(b)
    return f


def write(f, d):
    return exact(f, encode(d))


def folder(k):
    return RUNS / valid(k)


def pin(k):
    return folder(k) / "graph.json"


def photo(k):
    return folder(k) / "image.png"


def verify(k):
    p = folder(k)
    r = read(p / "receipt.json")
    g = read(pin(k))
    plan = read(p / "plan.json")
    if (
        r["sha"] != digest(photo(k))
        or r["graph"] != digest(pin(k))
        or r["history"] != digest(p / "history.json")
        or r["graph"] != plan["sha"]
        or read(p / "history.json")["prompt"][2] != g
        or r["size"] != plan["size"]
    ):
        raise ValueError(f"Stale {k}")
    with Image.open(photo(k)) as im:
        if list(im.size) != r["size"] or im.format != "PNG":
            raise ValueError("Check shape and storage")
        im.verify()
    return r


def proof(k):
    verify(k)
    with Image.open(photo(k)) as f:
        return f.convert("RGB")


def models():
    t = read(HERE / "krea-pins.json")
    m = read(PARENT / "h3-models.json")
    for k, item in m["files"].items():
        t[k] = [
            f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{k}",
            item["sha256"],
        ]
    return t
