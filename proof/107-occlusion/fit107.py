"""Cross the rigid placement and arch shape experiments with fixed cameras."""

from time import monotonic
from collections import Counter
import argparse
import numpy as np
from data107 import OUT, valid, write, read, digest, source
from evidence107 import evidence, MODELS
from harness.visible_arch import Exposure, ArchFrame, fit
from inspection.contacts import Contacts
from inspection.enamel_evidence import Rays


def rank_change(rays, side, offset):
    labels = rays.labels.copy()
    current = side * labels
    # Compare identical pixels. Keep the four near-side ranks only on
    # the challenged bearing, including on the offset-zero reference.
    valid = (current >= 1) & (current <= 4)
    changed = current[valid] + offset
    labels.fill(0)
    labels[valid] = side * np.where(changed <= 0, changed - 1, changed)
    return Rays(rays.positive, labels, rays.excluded)


def assess(f, x, t, lab, mode, lens):
    info = {}
    for k in f.order:
        obs = evidence(f.images[k], mode)
        frame = f.project(lens, k)
        q = frame.labels(x, t, lab)
        pos = {}
        for j in np.unique(obs.labels):
            if j:
                at = obs.labels == j
                pos[str(j)] = dict(
                    samples=int(at.sum()),
                    same=float((q[at] == j).mean()),
                    any=float((q[at] != 0).mean()),
                )
        stats = obs.compare(q)
        info[k] = dict(
            **stats,
            coverage=1.0 - stats["absent"] / stats["n"],
            agreement=1.0 - stats["wrong"] / stats["labelled"],
            loss=obs.loss(q),
            detail=pos,
        )
    return info


def vector(v, t, labels):
    def group(j):
        return v[np.unique(t[labels == j])]

    points = {j: group(j) for j in np.unique(labels) if j}
    c = {j: p.mean(0) for j, p in points.items()}
    center = (c[-1] + c[1]) * 0.5

    def spans(k):
        a, b = points[-k], points[k]
        return dict(
            width=float((c[k] - c[-k])[0]),
            depth=float(center[2] - 0.5 * (c[k] + c[-k])[2]),
            height=float((np.ptp(a[:, 1]) + np.ptp(b[:, 1])) * 0.5),
        )

    return dict(front=center.tolist(), by_rank=[spans(k) for k in range(1, 8)])


def shape(v, x, t, labels):
    e = np.unique(
        np.sort(np.vstack((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]])), axis=1), axis=0
    )

    def length(a):
        return np.linalg.norm(a[e[:, 1]] - a[e[:, 0]], axis=1)

    strain = length(x) / length(v)
    offset = np.linalg.norm(x - v, axis=1)
    return dict(
        displacement=np.quantile(offset, [0.5, 0.9, 1.0]).tolist(),
        edge_ratio=np.quantile(strain, [0.0, 0.05, 0.5, 0.95, 1.0]).tolist(),
        form=vector(x, t, labels),
    )


def contacts(p, x):
    # Test the merged upper assembly in the unchanged rest and smile. The
    # labels below distinguish all intra-arch from opposite-arch insertions.
    t, part, upper = p["tri"], p["part"], p["upper"]
    names = np.array(
        [
            "none",
            "skin",
            "eye",
            "iris",
            "pupil",
            "upper",
            "lower",
            "tongue",
            "lower gum",
        ]
    )[part].astype("<U12")
    names[upper & (part == 8)] = "upper gum"
    result = {}
    with Contacts(p["neutral"], t) as tree:
        for key in ["neutral", "action"]:
            now = p[key].copy()
            now[p["points"]] = x
            hit = tree.pairs(now)
            a, b = hit.T
            own = upper[a] & upper[b] & ((part[a] == 8) ^ (part[b] == 8))
            bad = hit[(upper[a] | upper[b]) & ~own]
            result[key] = dict(
                Counter("/".join(sorted([names[i], names[j]])) for i, j in bad)
            )
    return result


def case(
    f,
    mesh,
    mode,
    lens,
    kind,
    *,
    views=None,
    stride=2,
    identity=1.0,
    exclusion=1.0,
    regular=0.015,
    iters=16,
    challenge="",
    shift=0,
    offset=(0.0, 0.0, 0.0),
    watch=False,
):
    v, t, lab = f.arch(mesh)
    p = v + offset
    active = tuple(f.order) if views is None else tuple(views)
    if (
        not active
        or not set(active).issubset(f.order)
        or len(active) != len(set(active))
    ):
        raise ValueError("Check training subset")
    obs = {}
    for k in active:
        a = evidence(f.images[k], mode)
        if challenge == k:
            a = rank_change(a, 1 if k == "left" else -1, shift)
        obs[k] = Exposure.from_rays(
            f.project(lens, k), a, stride=stride, identity=identity, exclusion=exclusion
        )
    model = ArchFrame(p, t, lab, kind)
    x, fitlog = fit(model, t, lab, obs, regular=regular, iters=iters)
    stats = assess(f, x, t, lab, mode, lens)
    detail = shape(v, x, t, lab)
    mean = {
        k: float(np.mean([r[k] for r in stats.values()]))
        for k in ["coverage", "agreement", "loss"]
    }
    if mode == "known":
        truth = f.arch("contour3")[0]
        if not np.array_equal(f.arch("contour3")[1], t) or not np.array_equal(
            f.arch("contour3")[2], lab
        ):
            raise ValueError("Different template in control")
        error = np.linalg.norm(truth - x, axis=1)
        detail["error"] = np.quantile(error, [0.5, 0.9, 1.0]).tolist()
        visible = np.unique(t[(np.abs(lab) <= 4) & (lab != 0)])
        detail["near_error"] = np.quantile(error[visible], [0.5, 0.9, 1.0]).tolist()
    if watch:
        detail["contacts"] = contacts(
            f.poses["slip3"] if mode != "known" else f.poses["contour3"], x
        )
    report = dict(
        mesh=mesh,
        mode=mode,
        lens=lens,
        kind=kind,
        active=active,
        fit=fitlog,
        stats=stats,
        mean=mean,
        shape=detail,
        settings=dict(
            stride=stride,
            identity=identity,
            exclusion=exclusion,
            regular=regular,
            iters=iters,
            challenge=challenge,
            shift=shift,
            offset=offset,
        ),
    )
    return x, report


def experiments(variant):
    if variant == "control":
        for prior in ("contour3", "rimclean1"):
            for mode in ("translation", "rigid", "similarity", "arch"):
                for lens in ("individual", "recorded"):
                    prm = dict(
                        offset=(
                            [-2.0, 2.0, -3.0]
                            if prior == "contour3"
                            else [0.0, 0.0, 0.0]
                        )
                    )
                    yield f"{prior}_{lens}_{mode}", (prior, "known", lens, mode), prm
        return
    if variant == "photo":
        for prior in ("rimclean1", "contour3"):
            for lens in MODELS:
                for mode in ("translation", "rigid", "similarity", "arch"):
                    yield f"{prior}_{lens}_{mode}", (prior, "photo", lens, mode), dict(
                        watch=mode == "arch"
                    )
        return
    raise ValueError("Unknown group")


def run(
    tag, variant="control", source_name="fields1", stride=2, regular=0.015, iters=16
):
    t0 = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    f = source(source_name)
    results, poses = {}, {}
    for k, args, params in experiments(variant):
        x, r = case(f, *args, **params, stride=stride, regular=regular, iters=iters)
        results[k] = r
        poses[k] = x
        mean = r["mean"]
        print(
            k,
            round(mean["agreement"], 3),
            round(mean["loss"], 3),
            np.round(
                r["shape"].get("near_error", r["shape"]["displacement"]), 2
            ).tolist(),
            round(monotonic() - t0, 2),
            flush=True,
        )
    np.savez_compressed(out / "fits.npz", **poses)
    seconds = round(monotonic() - t0, 2)
    write(
        out / "fits.json",
        dict(
            source=source_name,
            inputs=f.meta["seal"],
            variant=variant,
            results=results,
            file=digest(out / "fits.npz"),
            seconds=seconds,
        ),
    )
    print(tag, seconds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--variant", choices=["control", "photo"], default="control")
    cli.add_argument("--source-name", default="fields1")
    cli.add_argument("--stride", type=int, default=2)
    cli.add_argument("--regular", type=float, default=0.015)
    cli.add_argument("--iters", type=int, default=16)
    run(**vars(cli.parse_args()))
