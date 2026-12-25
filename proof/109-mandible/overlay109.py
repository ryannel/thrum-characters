"""Visualise the upper-edge budget on the unshifted photograph and the evaluated rig."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image
from poses109 import OUT, valid, digest, write, read, load
from local108 import Model, STEP
from separate109 import pose
from proof109 import picture
from window109 import extract
from evidence107 import patch
from smile104 import panel


def mark(v, labels, ref):
    data = v.z["rgb"].copy()
    x = ref.x
    visible = labels[:, x] == 7
    mask = visible.any(0)
    y = (len(visible) - np.argmax(visible[::-1], axis=0)).astype(int)
    # Highest numerical coordinate allowed by gap, visible lower enamel
    # and aperture alone. Display the actual edge and the allowance.
    room = (ref.floor - ref.gaps[0] - ref.exposure[0]) / STEP
    limit = np.rint(room).astype(int)
    tint = data.copy()
    for col, d, j, ok in zip(x, y, limit, mask, strict=True):
        if not ok:
            continue
        if d > j:
            tint[max(j, 0) : d, col] = [251, 52, 84]
    data = np.clip(0.6 * tint + 0.4 * data, 0, 255).astype("uint8")
    use = (x[mask], y[mask], limit[mask])
    for offset in (-1, 0):
        j = use[1] + offset
        i = use[2] + offset
        data[np.clip(j, 0, len(data) - 1), use[0]] = [255, 185, 63]
        data[np.clip(i, 0, len(data) - 1), use[0]] = [68, 255, 226]
    return Image.fromarray(data)


def run(tag, source):
    out = OUT / valid(tag)
    out.mkdir()
    tick = monotonic()
    report = read(OUT / valid(source) / "window.json")
    cache = report["cache"]
    d, db = load(cache)
    if report["sha"] != digest(OUT / cache / "study.json"):
        raise ValueError("Check rig")
    m = Model(d["src"], d["travel"])
    if m.seal != report["targets"]:
        raise ValueError("Check observations")
    images = {}
    try:
        for a, row in report["results"].items():
            baseline = pose(m, db[a], 0, "live")
            series = []
            for k in ("front", "low", "right45"):
                if k not in row["views"]:
                    continue
                q = row["views"][k]
                tab = q["series"]["inside"][0]
                v = m.views[a][k]
                frame, labels = picture(m, v, baseline, 58)
                ref = extract(v)
                z = v.z
                y, x = np.nonzero(z["opening_likely"])
                center = np.array([np.median(x), np.median(y)])

                def tile(im):
                    return patch(im, center, (176, 98))

                observed = tile(Image.fromarray(z["rgb"]))
                annotated = tile(mark(v, labels, ref))
                short = tab["possible"]["shortage"]
                desc = {"front": "Front", "right45": "Turn", "low": "From below"}[k]
                series.append(
                    [
                        (observed, desc + "    " + a.upper()),
                        (tile(frame), "Median shortage   %.2f mm" % short["bias"]),
                        (
                            annotated,
                            "Too little room   %.2f of %.2f mm"
                            % (tab["possible"]["rejected_mm"], tab["upper_mm"]),
                        ),
                    ]
                )
            path = out / (a + ".png")
            panel(
                ["Photograph", "Current sculpt", "Teal limit  /  Gold upper edge"],
                (422, 235),
                series,
            ).save(path)
            images[a] = digest(path)
            print(a, round(monotonic() - tick, 2), flush=True)
    finally:
        m.close()
    write(
        out / "overlay.json",
        dict(
            files=images,
            source=source,
            receipt=digest(OUT / source / "window.json"),
            seconds=round(monotonic() - tick, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("source")
    run(**vars(cli.parse_args()))
