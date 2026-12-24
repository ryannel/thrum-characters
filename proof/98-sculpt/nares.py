"""Adapt the original HM08 alar modes to the calibrated whole-person front and side windows."""

import numpy as np
from types import SimpleNamespace
import time, cv2, argparse
from target import HOME, write, digest, read, RAW, verify
from details import window, exposure
from likeness import reload
from PIL import Image
from base import triangles, catmull
from harness.elastic import limit_operator, all_halves
from harness.surface import ratio
from harness.contact import crossings
from harness.orbit import rotate
from harness.patch import subset
import nostril_fit as nf
from studio import save, board
from carve import store


def local_model(layers):
    raw = layers[0]
    v, q = raw["v"], raw["q"]
    head, faces = subset(q, np.linalg.norm(v - v[317], axis=1) < 0.064, 4)
    st = None
    Q = faces
    n = len(head)
    for layer in layers[1:]:
        op, Q = catmull(n, Q)
        st = op if st is None else op @ st
        n = op.shape[0]
    st = limit_operator(Q, n) @ st

    # Match the patch to each parent quad in full body order.
    def key(quad):
        return quad[:, 0].astype(np.int64) * len(v) + quad[:, 1]

    use = np.isin(key(q), key(head[faces]))
    if not np.array_equal(head[faces], q[use]):
        raise ValueError("Check seed order")
    sub = layers[-1]["q"][np.repeat(use, 4 ** (len(layers) - 1))]
    ids = np.empty(n, int)
    ids[Q.ravel()] = sub.ravel()
    if not np.array_equal(ids[Q], sub):
        raise ValueError("Check patch")
    fine = limit_operator(Q, n) @ layers[-1]["v"][ids]
    cage = v[head] * 10
    local = np.full(len(v), -1)
    local[head] = np.arange(len(head))
    if any(
        (local[nf.pair(a, side)] < 0).any()
        for side in (-1, 1)
        for a in (nf.RIM, nf.WALL, nf.CUP, nf.outer)
    ):
        raise ValueError("Incomplete nose patch")
    model = SimpleNamespace(
        ids=head,
        local=local,
        cage=cage,
        base=cage,
        faces=faces,
        stencil=st,
        v=fine * 10,
        tri=triangles(Q),
    )
    return SimpleNamespace(v=v * 10), model


def measurements(v, cams, reference, keys):
    samples = []
    checks = []
    for key in keys:
        w = window(key)
        target = exposure(reference, key)
        verify(target)
        with Image.open(RAW / target["job"] / "image.png") as original:
            image = np.asarray(original.crop(tuple(w["box"])).convert("RGB"))
        f = cams[key]
        sensor, shift = f.fitted()
        R = rotate(sensor.cam[None])[0]
        scaling = np.asarray(image.shape[1::-1]) / sensor.view.size
        for sign in (-1, 1):
            side = R[2, 0] * sign
            if key != "front" and side < 0.0:
                continue
            base = v[nf.pair(nf.RIM, sign)].mean(0)
            p = f.raw(base[None])[0]
            xy = (p[:2] + 0.5) * scaling - 0.5
            px = (
                scaling
                * sensor.cam[2]
                / ((1.0 - sensor.cam[6] * p[2]) * sensor.view.pitch * 1000)
            )
            factor = nf.RATE / px
            M = np.c_[np.diag(factor), nf.CENTRE - xy * factor]
            tile = cv2.warpAffine(
                image,
                M,
                (nf.WIDTH, nf.HEIGHT),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            result = nf.aperture(tile)
            if result is None:
                continue
            mask, trust = result
            m = nf.describe(mask, sign)
            print(key, sign, round(trust, 3), m.round(2), flush=True)
            if trust < 0.08:
                continue
            # This inherited local solver uses decimetres. Keep its temporary
            # basis isolated here and return all displacement layers in metres.
            samples.append(
                dict(
                    key=key,
                    sign=sign,
                    r=R,
                    side=side,
                    center=base * 10,
                    target=m,
                    trust=trust,
                    crest=nf.crest(mask),
                )
            )
            checks.append((tile, mask))
    return samples, checks


def measure_masks(fit, s, samples, checks, delta, out):
    ids, t, d = nf.local(fit, s)
    old = s.v[ids]
    new = old + s.stencil[ids] @ (delta * 10)
    report = []
    rows = []

    def thumb(mask):
        return Image.fromarray(np.uint8(255 * np.repeat(mask[..., None], 3, axis=-1)))

    for a, (tile, mask) in zip(samples, checks):
        u = nf.project(old, t, d, a)
        p = nf.project(new, t, d, a)
        score = lambda v: round(float(np.linalg.norm(nf.residual(v, t, d, [a]))), 4)
        report.append(
            dict(
                side=a["sign"],
                key=a["key"],
                trust=round(float(a["trust"]), 4),
                before=score(old),
                after=score(new),
                goal=a["target"].tolist(),
                initial=nf.describe(u, a["sign"]).tolist(),
                result=nf.describe(p, a["sign"]).tolist(),
            )
        )
        rows.append([Image.fromarray(tile), thumb(mask), thumb(u), thumb(p)])
    save(
        board(rows, ["Reference", "Trough", "Original", "New"]), out / "masks.jpg", 1200
    )
    return report


def fit_nose(layers, out, source, amount=1.0, prior=0.0, vertical=0.0):
    v = layers[0]["v"]
    cams = reload(v, HOME / "lenses")
    fit, s = local_model(layers)
    samples, checks = measurements(
        v,
        cams,
        read(HOME / "lock.json"),
        ["front", "left45", "right45", "left", "right"],
    )
    if not {x["sign"] for x in samples if x["key"] == "front"} == {-1, 1}:
        raise ValueError("No matching front pair")
    change, x = nf.optimise(fit, s, samples)
    if prior:
        table, preferred, *_ = nf.modes(fit, s)
        change = (1.0 - prior) * change + prior * np.einsum(
            "i,ijk->jk", preferred, table
        )
    # Reject unattainable movements instead of carving into a blind cap.
    change *= min(amount, 0.0034 / (np.linalg.norm(change, axis=1).max() * 0.1))
    delta = np.zeros_like(v)
    delta[s.ids] = change * 0.1
    if vertical:
        radius = np.linalg.norm(v - v[317], axis=1)
        delta[:, 1] += vertical * 0.001 * np.exp(-0.5 * (radius / 0.016) ** 2)
    for gain in [1.0, 0.86, 0.7, 0.5, 0.3]:
        result = []
        offset = delta * gain
        for i, layer in enumerate(layers):
            if i:
                op, q = catmull(len(offset), layers[i - 1]["q"])
                offset = op @ offset
            else:
                q = layer["q"]
            ix, sub = subset(q, np.linalg.norm(offset, axis=1) > 1.0e-7, 4)
            before = layer["v"][ix]
            after = before + offset[ix]
            smooth = limit_operator(sub, len(before))
            t = all_halves(sub)
            result.append(
                dict(
                    minimum=float(
                        min(
                            np.min(ratio(before, after, t)),
                            np.min(ratio(smooth @ before, smooth @ after, t)),
                        )
                    ),
                    raw=int(len(crossings(after, triangles(sub)))),
                    limit=int(len(crossings(smooth @ after, triangles(sub)))),
                )
            )
        if all(r["minimum"] > 0.32 and not (r["raw"] or r["limit"]) for r in result):
            break
    else:
        raise ValueError("No clean solution")
    delta *= gain
    record = measure_masks(fit, s, samples, checks, delta[s.ids], out)
    if sum(a["after"] ** 2 for a in record) >= sum(a["before"] ** 2 for a in record):
        raise ValueError("No improvement to projected apertures")
    history = dict(
        x=x.tolist(),
        quality=result,
        gain=gain,
        peaks=record,
        peak_mm=float(np.linalg.norm(delta, axis=1).max() * 1000),
    )
    print(
        "gain",
        gain,
        history["peak_mm"],
        [(a["before"], a["after"]) for a in record],
        flush=True,
    )
    return delta, history


def propagate(layers, d):
    for i, layer in enumerate(layers):
        if i:
            op, q = catmull(len(d), layers[i - 1]["q"])
            if not np.array_equal(layer["q"], q):
                raise ValueError("Check subdivision")
            d = op @ d
        else:
            layer["delta"] += d
        layer["v"] += d


def run(label, source, amount, prior, vertical):
    report = dict(options=locals().copy())
    start = time.monotonic()
    out, src = HOME / label, HOME / source
    if out == src:
        raise ValueError("Keep the control")
    out.mkdir(exist_ok=True, parents=True)
    layers = [dict(np.load(src / f"level{i}.npz")) for i in range(3)]
    d, report["fit"] = fit_nose(layers, out, source, amount, prior, vertical)
    propagate(layers, d)
    store(src, out, layers, set(range(3)))
    report.update(parent=digest(src / "level2.npz"), seconds=time.monotonic() - start)
    write(out / "nares.json", report)
    print("seconds", report["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="tonal10")
    cli.add_argument("--label", required=True)
    for key, x in [("amount", 1.0), ("prior", 0.0), ("vertical", 0.0)]:
        cli.add_argument("--" + key, type=float, default=x)
    run(**vars(cli.parse_args()))
