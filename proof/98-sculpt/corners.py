"""Anatomical corrections to the two joined eyelids and lip contact region."""

from target import HOME, write, digest
from nares import propagate
from carve import store
from guides import traces
from likeness import reload
from multires import limit
from harness.apertures import corner, MouthWarp
from harness.patch import subset
from harness.contact import crossings
from harness.surface import ratio
from harness.elastic import all_halves, limit_operator
from harness.optics import shell
from base import triangles, catmull
import numpy as np
import argparse, time


def run(
    label,
    source="rim1",
    medial=1.0,
    open_mm=0.45,
    width=1.0,
    bow=1.0,
    fullness=0.0,
    curves="traces",
):
    info = dict(options=locals().copy())
    t = time.monotonic()
    out, src = HOME / label, HOME / source
    if src == out:
        raise ValueError("Check label")
    out.mkdir(exist_ok=True, parents=True)
    layers = [dict(np.load(src / f"level{i}.npz")) for i in range(3)]
    before = [a["v"].copy() for a in layers]
    v, q = layers[0]["v"], layers[0]["q"]
    data = dict(np.load(src / "blink.npz"))
    shapes = dict(np.load(src / "face.npz"))
    base = limit(layers[-1]["v"], layers[-1]["q"])
    s = reload(v, HOME / "lenses")["front"]
    m = MouthWarp(base, s, traces(curves)[0]["seam"])
    info["measured_width"] = float(m.scale)

    def warp(y):
        return m(y, width, bow, fullness)

    d = warp(v)
    for k in shapes:
        shapes[k] += warp(v + shapes[k]) - d
    eyes = {}
    for side, sign in [("Left", 1), ("Right", -1)]:
        c, r = data[side]
        eyes[side] = (c, r)
        rows = data[side + "rings"]
        key = "eyeBlink" + side
        dv = corner(v, q, rows, c, r, sign, medial, open_mm)
        closed = corner(v + shapes[key], q, rows, c, r, sign, medial, open_mm, True)
        d += dv
        shapes[key] += closed - dv
    propagate(layers, d)
    print(
        "lateral",
        info["measured_width"],
        "peak",
        np.max(np.linalg.norm(d, axis=1)) * 1000,
    )
    blink = shapes["eyeBlinkLeft"] + shapes["eyeBlinkRight"]
    clean = True
    for i, layer in enumerate(layers):
        if i:
            op, _ = catmull(len(blink), layers[i - 1]["q"])
            blink = op @ blink
        pos = layer["v"]
        idx, quad = subset(
            layer["q"], np.linalg.norm(before[i] - pos, axis=1) > 0.0000001, 5
        )
        coarse = before[i][idx]
        tri = triangles(quad)
        f = all_halves(quad)
        base = pos[idx]
        S = limit_operator(quad, len(idx))
        quality = float(
            min(ratio(coarse, base, f).min(), ratio(S @ coarse, S @ base, f).min())
        )
        rec = dict(area=quality, raw=int(len(crossings(base, tri))))
        globe = []
        shell_tri = []
        n = len(idx)
        for c, r in eyes.values():
            ball, tags, _ = shell(r)
            globe.append(ball + c)
            shell_tri.append(tags + n)
            n += len(ball)
        tf = np.vstack([tri, *shell_tri])

        def test(points):
            pp = np.vstack([points, *globe])
            return int(len(crossings(pp, tf)))

        rec["cage"] = [test(base + blink[idx] * x) for x in [0.0, 0.5, 1.0]]
        rec["surface"] = [
            test(S @ (base + blink[idx] * x)) for x in np.linspace(0.0, 1.0, 9)
        ]
        info[str(i)] = rec
        # Blender displays the actual cage at zero. Its unsampled limit is diagnostic.
        clean &= not any((rec["surface"] if i else []) + rec["cage"]) and quality > 0.18
        print(i, rec, flush=True)
    info["check_passed"] = bool(clean)
    if clean:
        store(src, out, layers, set(range(3)))
        np.savez_compressed(out / "face.npz", **shapes)
    info.update(parent=digest(src / "level2.npz"), seconds=time.monotonic() - t)
    write(out / "corners.json", info)
    print("seconds", info["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="rim1")
    cli.add_argument("--label", required=True)
    for k, x in [
        ("medial", 1.0),
        ("open-mm", 0.45),
        ("width", 1.0),
        ("bow", 1.0),
        ("fullness", 0.0),
    ]:
        cli.add_argument("--" + k, type=float, default=x)
    cli.add_argument("--curves", default="traces")
    run(**vars(cli.parse_args()))
