"""Reproduce the original detector before judging changes to the light or optics."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from source_geometry import ORDER
from face_angles import recorded
from targets100 import source
from cache100 import ROOT, valid, write, read
from inspection.records import checksum
from inspection.pupil_anchor import probe
from inspection.plane import Plane
from pupil_check import plate
from plates import label, INK, BG, MINT

OUT = ROOT / ".cache/review105"
IMG = ROOT / ".cache/review101"


def inputs(actions):
    p = IMG / "skullcheck3" / "pairs.json"
    db = read(p)
    eyes = read(IMG / "eyesfix1/eye.json")
    if eyes["source"] != checksum(p):
        raise ValueError("Check original eye registration")
    spec, _, _ = recorded(db["records"])
    for k in ORDER:
        c = spec["records"][k]
        markers = source(c["rest"])[1]
        for act in actions:
            live = plate(db, k, act)
            if live is None:
                continue
            image, warp, sha = live
            for mark, side in [(468, "R"), (473, "L")]:
                if (k, side) in [("left", "R"), ("right", "L")]:
                    continue
                code = k + "_" + side
                old = eyes["observations"][act][code]
                pl = Plane(markers[mark], c["pitch"], (276, 184), 0.101)
                rgb = pl.photo(image, warp)
                observed = probe(rgb, pl.step)
                if old["source"] != sha or any(
                    v != old[key] for key, v in observed.items()
                ):
                    raise ValueError("Changed eye observation " + code)
                yield act, code, pl, rgb, observed, sha


def overview(tag, actions=("neutral", "smile", "aa", "ee", "bite")):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    shots = list(inputs(actions))
    w, h = 235, 185
    rows = {}
    board = Image.new("RGB", (w * 6, h * ((len(shots) + 5) // 6)), BG)
    g = ImageDraw.Draw(board)
    for i, (act, k, pl, rgb, obs, sha) in enumerate(shots):
        loc = obs.get("xy", (np.array(pl.size) - 1.0) * 0.5)
        u, v = np.rint(loc).astype(int)
        crop = Image.fromarray(rgb).crop((u - 42, v - 32, u + 42, v + 32))
        x = w * (i % 6)
        y = h * (i // 6)
        key = act + "_" + k
        board.paste(crop.resize((211, 161), Image.Resampling.BICUBIC), (x, y + 21))
        hint = f"  {obs['area']:.2f}" if "area" in obs else "   unknown"
        label(g, (x, y), key + hint, 14, INK)
        rows[key] = dict(target=obs, source=sha)
    board.save(out / "eyes.jpg", quality=98, subsampling=0)
    write(
        out / "observations.json",
        dict(images=rows, seconds=round(monotonic() - tick, 2)),
    )
    print(tag, len(shots), round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    overview(**vars(cli.parse_args()))
