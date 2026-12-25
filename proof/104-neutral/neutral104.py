"""One neutral mesh, five registered images. No expression pixels in the solver."""

from dataclasses import dataclass
from time import monotonic
import argparse
import numpy as np
from PIL import Image, ImageDraw
from inspection.plane import Plane
from inspection.projection import draw
from inspection.records import checksum, signature
from registered import performance, registered
from synthetic102 import key
from meter102 import synthetic
from depth_inputs import repeated
from cache100 import ROOT, verify, valid, write, read
from take100 import portrait_layout
from face_angles import recorded
from outline_run import calibration
from known import BASE, ORDER
from harness.stage import Lens
from plates import label, BG, MINT, INK, clay

OUT = ROOT / ".cache/review104"
IMAGES = ROOT / ".cache/review101"
CONTROL = "contour3"
SETTING = "origin2"
LEVEL = 2


@dataclass
class Plate:
    plane: Plane
    image: np.ndarray
    foreground: np.ndarray
    normals: np.ndarray
    depths: np.ndarray
    valid: np.ndarray
    pins: dict


@dataclass
class Session:
    mesh: object
    plates: dict
    starts: dict
    anchor: np.ndarray
    meta: dict


def plate(c, pitch, width):
    ratio = c.size[0] / width
    if not (240 <= width <= 1280 and width % 4 == 0 and c.size[1] == c.size[0] * 1.25):
        raise ValueError("Check screen size")
    return Plane((c.size - 1.0) * 0.5, pitch, (width, width * 5 // 4), pitch * ratio)


def develop(c, record, width):
    name = record["rest"]
    row = verify(name)
    if row["sha"] != record["photo"] or list(c.size) != row["size"]:
        raise ValueError("Photo changed")
    pl = plate(c, float(record["pitch"]), width)
    pair, rgb = registered(pl, name, np.eye(2, 3))
    mask = portrait_layout(name, width=width)["foreground"].astype(bool)
    n, z, ok = (
        np.array([getattr(x, t) for x in pair]) for t in ("normal", "z", "valid")
    )
    return Plate(pl, rgb, mask, n, z, ok, dict(source=row["sha"], label=name))


def control(c, meta, mesh, truth, width, exact):
    # Use the same sampling pitch as the starting camera, even for the
    # instrument on the control. Never calibrate using the answer.
    pl = plate(c, 1.0 / c.focal, width)
    k = key(meta["pose"], meta["view"])
    scale = c.size[0] / width
    affine = np.column_stack([np.eye(2) * scale, np.full(2, (scale - 1) * 0.5)])
    src = BASE / "sensor1" / k / "image.png"
    if checksum(src) != meta["sha"] or meta["subject"]["asset"] != mesh.sha:
        raise ValueError("Check control source")
    rgb = np.array(
        Image.open(src).convert("RGB").resize(pl.size, Image.Resampling.LANCZOS)
    )
    rig = draw(truth, pl, mesh.neutral, mesh.tri, mesh.part)
    mask = rig.hit >= 0
    if exact:
        n = np.stack([rig.normal] * 2)
        z = np.stack([rig.depth] * 2)
        ok = np.stack([mask] * 2)
        stamps = []
    else:
        n, z, stamps = repeated(meta, c, affine, mask.shape)
        ok = np.isfinite(z) & np.isfinite(n).all(-1)
        n[~ok] = 0.0
        z[~ok] = 0.0
    return Plate(
        pl, rgb, mask, n, z, ok, dict(source=meta["sha"], label=k, fields=stamps)
    )


def load(mode, width=432, *, master=None):
    if mode not in ("photo", "exact", "instrument"):
        raise ValueError("Check sample")
    info, cams = calibration(SETTING)
    spec, data, _ = recorded("angles")
    asset = master or (CONTROL if mode != "photo" else "slip3")
    mesh = next(performance(asset, ["smile"], LEVEL))[1]
    plates = {}
    shots = synthetic() if mode != "photo" else {}
    for k in ORDER:
        c = cams["recorded"][k]
        if mode == "photo":
            obs = develop(c, spec["records"][k], width)
        else:
            meta = shots[key("still", k)]
            if (
                signature(info["calibration"]["individual"])
                != meta["subject"]["lenses"]
            ):
                raise ValueError("Check control camera")
            obs = control(c, meta, mesh, cams["individual"][k], width, mode == "exact")
        if (
            obs.foreground.shape != obs.valid.shape[1:]
            or obs.image.shape[:-1] != obs.foreground.shape
            or obs.valid.shape != (2, *obs.foreground.shape)
            or obs.normals.shape != (*obs.valid.shape, 3)
            or not np.isfinite(obs.normals).all()
            or not np.isfinite(obs.depths).all()
        ):
            raise ValueError("Incomplete observation")
        plates[k] = obs
    anchor = data["limit"][[474, 493]].mean(0)
    meta = dict(
        mode=mode,
        width=width,
        actor=info["actor"],
        master=asset,
        sha=mesh.sha,
        settings=checksum(IMAGES / SETTING / "placement.json"),
        sources={k: v.pins for k, v in plates.items()},
    )
    return Session(mesh, plates, cams, anchor, meta)


def compare(session, states, file, viewnames=ORDER):
    first = session.plates[viewnames[0]]
    w, h = first.plane.size
    cell = (w + 6, h + 6)
    cols = len(states) + 1
    page = Image.new("RGB", (cell[0] * cols + 12, cell[1] * len(viewnames) + 72), BG)
    g = ImageDraw.Draw(page)
    for i, title in enumerate(["Reference", *states]):
        label(g, (10 + i * cell[0], 14), title, 25, INK, True)
    for j, k in enumerate(viewnames):
        obs = session.plates[k]
        pl = obs.plane
        y = 56 + j * cell[1]
        item = Image.fromarray(obs.image)
        page.paste(item, (9, y))
        for i, (name, (points, cams)) in enumerate(states.items(), 1):
            rr = draw(cams[k], pl, points, session.mesh.tri, session.mesh.part)
            rgb = clay(rr, pl.step, light=40 if k == "left" else -40)
            page.paste(rgb, (9 + cell[0] * i, y))
        g.rectangle((9, y, 150, y + 32), fill=BG)
        label(g, (16, y + 3), k, 20, MINT, True)
    page.save(file, quality=95, subsampling=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("mode", choices=("photo", "exact", "instrument"))
    cfg = cli.parse_args()
    start = monotonic()
    out = OUT / valid(cfg.tag)
    out.mkdir()
    s = load(cfg.mode)
    v = s.mesh.neutral
    print(s.anchor, v.shape, s.mesh.tri.shape, flush=True)
    compare(
        s,
        {k: (v, s.starts[k]) for k in ("recorded", "individual", "combined")},
        out / "prior.jpg",
    )
    write(out / "inputs.json", s.meta)
    print(cfg.tag, round(monotonic() - start, 2))
