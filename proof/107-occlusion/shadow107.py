"""Inject missed posterior enamel into an otherwise perfectly labelled control."""

import argparse
from time import monotonic
import numpy as np
from data107 import valid, write, source, OUT
from fit107 import assess, shape
from harness.visible_arch import Exposure, ArchFrame, fit
from inspection.enamel_evidence import pixels
from evidence107 import evidence


def run(tag, source_name="fields1"):
    out = OUT / valid(tag)
    out.mkdir()
    t0 = monotonic()
    f = source(source_name)
    results = {}
    for mesh in ("contour3", "rimclean1"):
        v, t, lab = f.arch(mesh)
        p = v + [-2.0, 2.0, -3.0] if mesh == "contour3" else v
        for affected in ("none", "low", "every"):
            for disputed in (False, True):
                if affected == "none" and disputed:
                    continue
                views = {}
                count = 0
                for k in f.order:
                    a = evidence(f.images[k], "known")
                    damaged = (abs(a.labels) >= 4) & (affected in (k, "every"))
                    neg = a.excluded | damaged
                    pos = a.positive & ~damaged
                    hints = a.labels if disputed else np.where(damaged, 0, a.labels)
                    b = pixels(pos, hints, neg, hints != 0)
                    count += int(damaged.sum())
                    views[k] = Exposure.from_rays(
                        f.project("individual", k), b, stride=2
                    )
                model = ArchFrame(p, t, lab, "arch")
                x, rec = fit(model, t, lab, views, iters=16)
                stats = assess(f, x, t, lab, "known", "individual")
                detail = shape(v, x, t, lab)
                error = np.linalg.norm(x - f.arch("contour3")[0], axis=1)
                near = np.unique(t[(abs(lab) <= 4) & (lab != 0)])
                if affected == "none":
                    baseline = x
                summary = dict(
                    full=float(np.mean([r["agreement"] for r in stats.values()])),
                    near_error=float(np.quantile(error[near], 0.9)),
                    difference=float(
                        np.quantile(np.linalg.norm(x - baseline, axis=1)[near], 0.9)
                    ),
                    depth=detail["form"]["by_rank"][2]["depth"],
                )
                label = f"{mesh}_{affected}_{int(disputed)}"
                results[label] = dict(
                    dropped=count,
                    labels_survive=disputed,
                    scores=summary,
                    stats=stats,
                    fit=rec,
                )
                print(label, count, np.round(list(summary.values()), 3))
    write(
        out / "shadow.json",
        dict(
            source=source_name,
            inputs=f.meta["seal"],
            results=results,
            seconds=round(monotonic() - t0, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source-name", default="fields1")
    run(**vars(cli.parse_args()))
