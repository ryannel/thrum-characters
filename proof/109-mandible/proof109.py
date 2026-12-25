"""Visual isolation of interior motion and the same jaw control with full skin coupling."""

from time import monotonic
from dataclasses import replace
import argparse
import numpy as np
from PIL import Image
from poses109 import OUT, valid, digest, write, load, read
from separate109 import pose, assess
from local108 import Model, STEP
from inspection.projection import directions, unit
from plates import clay
from smile104 import panel
from evidence107 import patch
from inspection.incisor_gap import sample


def picture(m, v, p, light):
    s, labels = m.project(v, p)
    n = unit(s.sample(directions(p, m.t), m.t) @ v.frame.lens.R.T)
    f = replace(s, normal=n.astype("f"))
    return clay(f, STEP, light=light), labels


def edges(v, b):
    if b is None:
        z = v.z
        top = z["upper_teeth_likely"]
        bottom = z["lower_teeth_likely"]
    else:
        top, bottom = b == 7, b == 3
    x = np.arange(len(top.T))
    mid = (
        np.median(x[v.z["upper_teeth_likely"].any(0)])
        if v.z["upper_teeth_likely"].any()
        else len(x) * 0.5
    )
    gap = sample(top, bottom, np.array([mid, top.shape[0] * 0.5]), STEP)
    return gap.report()


def run(tag, cache, report, mode="inside", light=43):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    d, db = load(cache)
    test = read(OUT / valid(report) / "audit.json")
    if test["targets"]["geometry"] != d["shape"]:
        raise ValueError("Check rig")
    m = Model(d["src"], d["travel"])
    res = {}
    try:
        for a, z in db.items():
            row = test["results"][a][mode]
            if not np.allclose(z["t"], row["t"], atol=1.0e-7):
                raise ValueError("Check levels")
            j = row["summary"]["best"]
            pose_ids = [(0, "live"), (j, "live"), (j, mode)]
            columns = []
            log = []
            for idx, c in pose_ids:
                p = pose(m, z, idx, c)
                col = assess(m, a, p, None)
                col.update(mode=c, index=idx, control=float(z["t"][idx]), gaps={})
                columns.append(p)
                log.append(col)
            frames = []
            target = {}
            for k in ("front", "low", "right45", "left", "right"):
                if k not in m.views[a]:
                    continue
                v = m.views[a][k]
                y, x = np.nonzero(v.z["whole_likely"])
                center = np.array([np.median(x), np.median(y)])
                frame = [(patch(Image.fromarray(v.z["rgb"]), center, (190, 120)), k)]
                target[k] = edges(v, None)
                for col, p in zip(log, columns, strict=True):
                    img, labels = picture(m, v, p, light if k == "left" else -light)
                    col["gaps"][k] = edges(v, labels)
                    fields = col["views"][k]["fields"]
                    score = [
                        "%.1f" % (fields[q]["dice"] * 100.0)
                        for q in ("opening", "lower_teeth")
                    ]
                    label = (
                        "Opening " + score[0] + "%    Lower " + score[1] + "%"
                        if fields["lower_teeth"]["weight"]
                        else "Lower teeth uncertain"
                    )
                    frame.append((patch(img, center, (190, 120)), label))
                frames.append(frame)

            def caption(x, y):
                return x + "   " + ("%.3f" % y["control"])

            names = [
                "Reference",
                caption("Rig", log[0]),
                caption("All", log[1]),
                caption(mode.title(), log[2]),
            ]
            panel(names, (380, 240), frames).save(
                out / (a + ".jpg"), quality=96, subsampling=0
            )
            res[a] = dict(measures=log, observed=target)
            print(a, log[-1]["contacts"], round(monotonic() - tick, 2), flush=True)
    finally:
        m.close()
    write(
        out / "audit.json",
        dict(
            cache=cache,
            sha=digest(OUT / cache / "study.json"),
            controls=digest(OUT / report / "audit.json"),
            report=report,
            mode=mode,
            light=light,
            results=res,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(tag, round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("cache")
    cli.add_argument("report")
    cli.add_argument("--mode", default="inside")
    cli.add_argument("--light", type=int, default=43)
    run(**vars(cli.parse_args()))
