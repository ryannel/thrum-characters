"""Extend a locked jaw/tissue response to single-control paths and a seated bite."""

from time import monotonic
import argparse
import numpy as np
from bind107 import controls, Stage
from trace107 import load, bind, masks
from data107 import valid, write, digest, OUT


def preserve_nose(m):
    # The upper sulcus and nasal entrance are spatial neighbours across
    # a gap. Follow the surface so the dental response can still move
    # the lining of the mouth independently of the nose.
    from nasal import RIM, WALL, CUP, outer, pair
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    idx = m["skin"]
    if not np.array_equal(idx, np.arange(len(idx))):
        raise ValueError("Check skin order")
    ids = np.r_[pair(RIM + WALL + CUP + outer, -1), pair(RIM + WALL + CUP + outer, 1)]
    roots = np.flatnonzero(np.isin(m["ix"][idx], ids))
    if len(roots) != len(ids):
        raise ValueError("Missing nasal supports")
    t = m["tri"][m["part"] == 1]
    e = np.unique(
        np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0
    )
    a, b = e.T
    d = np.linalg.norm(m["rest"][a] - m["rest"][b], axis=1)
    g = csr_matrix((d, (a, b)), shape=(len(idx), len(idx)))
    ring = np.unique(t[np.isin(t, roots).any(1)])
    dist = dijkstra(g, directed=False, indices=ring, min_only=True)
    u = np.clip(dist / 10.0, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def canopy(m):
    # Limit the support of the dental warp vertically. Displacements from
    # cheek and nose controls on the parent remain intact. Place the blend
    # between the upper enamel and the roof of the gum in rest space.
    part = masks(m)
    y = m["rest"][:, 1]
    ceiling = np.max(y[m["tri"][part == 8]])
    edge = np.max(y[m["tri"][part == 5]])
    if not 3.0 < ceiling - edge < 24.0:
        raise ValueError("Check gingiva height")
    u = np.clip((ceiling - y[m["skin"]]) / (ceiling - edge), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def run(
    tag,
    src="soft4",
    travel="travel6",
    study="seat1",
    group="lift14_travel",
    limit="surface",
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    prior, x = load(src, "bind")
    a = Stage(src, prior["travel"])
    rec, m = load(travel, "travel")
    d = bind(rec, m, study, group)
    if (
        rec["master"] != a.rec["master"]
        or rec["level"] != 0
        or not np.array_equal(m["ix"], a.m["ix"])
        or np.max(abs(m["rest"] - a.m["rest"])) > 1.0e-6
    ):
        raise ValueError("Wrong baseline")
    names, F = controls(rec, m, prior["settings"]["plan"])
    j = [names.index(n) for n in prior["report"]["channels"]]
    if not np.allclose(
        F[[rec["names"].index(k) for k in a.names], :][:, j],
        a.F,
        atol=0.000001,
        rtol=0.0,
    ):
        raise ValueError("Check shared poses")
    D = np.zeros((len(names), len(x["soft"]), 3))
    D[j] = x["shape"]
    active = x["active"].copy()
    if limit != "free":
        w = canopy(m) if limit == "height" else preserve_nose(m)
        D[:, m["skin"]] *= w[None, :, None]
        active[m["skin"]] *= w
    np.savez_compressed(
        out / "bind.npz", **dict(x, active=active, coeff=F, shape=D, dental=d)
    )
    write(
        out / "bind.json",
        dict(
            travel=travel,
            study=study,
            group=group,
            settings=prior["settings"],
            parent=src,
            parent_sha=digest(OUT / src / "bind.json"),
            inputs=[
                digest(OUT / travel / "travel.json"),
                digest(OUT / study / "jaws.json"),
            ],
            report=dict(channels=names, limit=limit),
            file=digest(out / "bind.npz"),
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(tag, D.shape, int((active == 0).sum()), round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--src", default="soft4")
    cli.add_argument("--travel", default="travel6")
    cli.add_argument("--study", default="seat1")
    cli.add_argument("--group", default="lift14_travel")
    cli.add_argument(
        "--limit", choices=["free", "height", "surface"], default="surface"
    )
    run(**vars(cli.parse_args()))
