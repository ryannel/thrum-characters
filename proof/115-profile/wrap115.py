"""Separate moving and stationary dental inputs to the original tissue transfer."""

import argparse
from time import monotonic
import numpy as np
from bind115 import (
    OUT,
    ARCH,
    valid,
    write,
    read,
    digest,
    Model,
    STEP,
    load,
    pose,
    fronts,
)
from wrap107 import Wrap
from trace107 import frame
from drive115 import leaders
from PIL import Image, ImageDraw, ImageFont


def compare(out, m, curves):
    pad = 8
    width, height = 252, 259
    chart = Image.new(
        "RGB", (4 * (width + pad) + pad, len(curves) * (height + 32) + 51), (23, 33, 40)
    )
    ink = ImageDraw.Draw(chart)
    color = (241, 238, 223)
    style = ImageFont.load_default(size=17)
    for i, (a, rows) in enumerate(curves.items()):
        v = m.views[a]["left"]
        q = v.z["rgb"]
        y = int(0.5 * (q.shape[0] - height))
        centre = int(q.shape[1] - 1 - np.nanmedian(v.edge[v.clip]))
        x = int(np.clip(centre - width * 0.42, 0, q.shape[1] - width))
        for j, (n, name) in enumerate(
            [
                ("stock", "Earlier rig"),
                ("upper", "Upper input"),
                ("lower", "Lower input"),
                ("full", "Both inputs"),
            ]
        ):
            left = pad + j * (width + pad)
            top = 43 + i * (height + 32)
            if not i:
                ink.text((left + 3, 11), name, font=style, fill=color)
            crop = Image.fromarray(q[y : y + height, x : x + width])
            draw = ImageDraw.Draw(crop)

            def line(xs, c):
                last = None
                for yy, xx in enumerate(xs[y : y + height]):
                    if np.isfinite(xx):
                        p = (int(round(q.shape[1] - 1 - xx - x)), yy)
                        if last:
                            draw.line([last, p], c, 2)
                        last = p
                    else:
                        last = None

            line(v.edge, (224, 158, 51))
            line(rows[n], (22, 202, 183))
            chart.paste(crop, (left, top))
            z = (rows[n] - v.edge)[v.clip] * STEP
            ink.text(
                (left + 3, top + 3 + height),
                f"{a.upper()}   {np.nanmean(z**2)**.5:.2f} mm RMS",
                font=style,
                fill=color,
            )
    chart.save(out / "wrap.jpg", quality=95, subsampling=0)


def run(tag, source="response1", actions=("aa", "smile", "bite")):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    d, data = load(source, "bind")
    bank, g = load(d["travel"], "travel")
    config = ARCH / d["config"] / "wrap.json"
    if bank["level"] != 0 or d["inputs"][2] != digest(config):
        raise ValueError("Check original cage")
    w = read(config)
    if w["mix"] != 1.0:
        raise ValueError("Expected live response")
    wrap = Wrap(g, w["width"], w["damp"], w["sites"])
    m = Model("soften2", "travel8")
    outputs = {}
    curves = {}
    try:
        for a in actions:
            rec = outputs[a] = {}
            view = m.views[a]["left"]
            lines = curves[a] = {}
            i = bank["names"].index("target/" + a)
            p0 = g["rest"] + g["d"][i]
            delta = data["dental"]
            moved = frame(g, i, delta)
            shift = (moved - p0)[g["teeth"]]
            arc = g["moving"]
            both = wrap.solve(p0, shift)
            upper = wrap.solve(p0, np.where(arc[:, None], 0.0, shift))
            lower = wrap.solve(p0, np.where(arc[:, None], shift, 0.0))
            if np.max(abs(upper + lower - both)) > 1.0e-6:
                raise ValueError("Non-additive input fields")
            skin = g["skin"]
            u = np.r_[skin, g["tongue"]]
            if not np.array_equal(u, wrap.free) or not np.array_equal(
                data["indices"], g["ix"][skin]
            ):
                raise ValueError("Control order")
            width = np.array([58.0, 54.0, 65.0])
            dist = abs(g["rest"][skin] - g["anchor"]) - width
            blend = np.clip(-np.max(dist, axis=1) / 16.0, 0.0, 1.0)
            blend = blend**2 * (3.0 - 2.0 * blend)
            wtr = np.r_[blend, np.ones(len(g["tongue"]))][:, None]
            stock = m.geometry(a)[1]
            compressed = pose(m, a, d, data, bank)
            teeth = m.m["teeth"]
            same = stock.copy()
            same[teeth] = compressed[teeth]
            for label, vec in [
                ("stock", None),
                ("off", None),
                ("upper", upper),
                ("lower", lower),
                ("full", both),
                ("bound", None),
            ]:
                p = (
                    stock
                    if label == "stock"
                    else compressed if label == "bound" else same
                )
                if vec is not None:
                    p = same + m.op @ (wtr * vec)
                rec[label] = fronts(m, a, p)
                r = rec[label]["views"]["left"]["bands"]
                s, lab = m.project(view, p)
                lines[label] = leaders(dict(part=s.part, labels=lab), view.sign)[0]
                print(
                    a,
                    label,
                    np.round([r[k]["rms"] for k in ("middle", "lower", "all")], 2),
                    rec[label]["contacts"],
                    flush=True,
                )
            independent = wrap.bind(i, delta)[wrap.free] - p0[wrap.free]
            if np.max(abs(independent - both)) > 1.0e-5:
                raise ValueError("Failed direct replay")
        compare(out, m, curves)
    finally:
        m.close()
    sec = round(monotonic() - tick, 2)
    write(
        out / "result.json",
        dict(
            source=source,
            receipt=digest(ARCH / source / "bind.json"),
            inputs=m.seal,
            results=outputs,
            seconds=sec,
        ),
    )
    print(tag, sec, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    run(**vars(cli.parse_args()))
