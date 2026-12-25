"""Compress posed tissue targets to an editable neutral plus response shapes."""

import argparse
from time import monotonic
import numpy as np
from scipy import sparse
from data107 import valid, read, write, digest, OUT
from trace107 import load, bind, sample, numbers
from wrap107 import Wrap


def controls(rec, m, plan):
    rows = [rec["states"][n]["controls"] for n in rec["names"]]
    keys = sorted(
        set(
            k
            for row in rows
            for k in row
            if k.startswith(("jaw", "cheek", "mouth", "tongue", "Detail ", "nose"))
        )
    )
    x = {k: np.array([r.get(k, 0.0) for r in rows]) for k in keys}
    x["Corrective jaw glide"] = m["glide"]
    if plan == "bones":
        x = {
            k: q
            for k, q in x.items()
            if k.startswith(("jaw", "tongue", "Corrective", "Detail "))
        }
    cols = [[], *[[k] for k in x]]
    weights = [np.ones(len(rows)), *x.values()]
    if plan != "linear":
        for key in ["jawOpen", "jawForward", "jawLeft", "jawRight", "tongueOut"] + [
            k for k in x if k.startswith("Detail ")
        ]:
            if key not in x:
                continue
            u = x[key]
            if key == "jawOpen":
                u = u + m["glide"]
            z = 4 * u * (1 - u)
            if np.max(abs(z)) < 0.001:
                continue
            weights.append(z)
            cols.append([key, key])
    if plan == "pairs":
        keys = [k for k in x if k.startswith("Detail ")]
        for i, k in enumerate(keys):
            for j in keys[i + 1 :]:
                v = x[k] * x[j] * 4
                if max(v) > 0.001:
                    weights.append(v)
                    cols.append([k, j])
    return cols, np.stack(weights, axis=-1)


def solve(rec, m, d, config, plan="simple", ridge=0.15):
    body = m["skin"]
    wrap = Wrap(m, config["width"], config["damp"], config["sites"])
    names, F = controls(rec, m, plan)
    n, c = F.shape
    soft = np.r_[body, m["tongue"]]
    desired = []
    for i in range(n):
        pos = wrap.bind(i, d, config["mix"])
        desired.append(pos[soft] - (m["rest"][soft] + m["d"][i, soft]))
    X = np.stack(desired)
    # Fade to the original at the boundary, with the entire tongue active.
    width = np.array([58.0, 54.0, 65.0])
    dist = abs(m["rest"][body] - m["anchor"]) - width
    blend = np.clip(-np.max(dist, axis=1) / 16.0, 0.0, 1.0)
    blend = blend**2 * (3.0 - 2.0 * blend)
    X[:, : len(body)] *= blend[None, :, None]
    X = X.reshape(n, -1)
    w = np.array(
        [10.0 if k == "rest" or k.startswith("target") else 1.0 for k in rec["names"]]
    )
    pen = np.full(c, ridge)
    pen[0] = 0.001
    A = F.T @ (w[:, None] * F) + np.diag(pen)
    data = np.linalg.solve(A, F.T @ (w[:, None] * X))
    dif = np.linalg.norm((X - F @ data).reshape(len(F), -1, 3), axis=-1)
    D = data.reshape(c, len(soft), 3)
    return dict(
        shape=D, soft=soft, coeff=F, active=np.r_[blend, np.ones(len(m["tongue"]))]
    ), dict(
        channels=names,
        condition=float(np.linalg.cond(A)),
        err=np.quantile(dif, [0.5, 0.9, 0.99, 1.0]).tolist(),
        peak=np.linalg.norm(D, axis=2).max(1).tolist(),
    )


def run(
    tag,
    travel="travel3",
    study="bite3",
    group="lift14_settled",
    config="wrap1",
    plan="simple",
    ridge=0.15,
):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    rec, m = load(travel, "travel")
    if rec["level"] != 0:
        raise ValueError("Check cage")
    d = bind(rec, m, study, group)
    cfg = read(OUT / valid(config) / "wrap.json")
    data, report = solve(rec, m, d, cfg, plan, ridge)
    print(
        tag,
        data["shape"].shape,
        np.round(report["err"], 3),
        round(monotonic() - start, 2),
        flush=True,
    )
    np.savez_compressed(out / "bind.npz", **data, dental=d, indices=m["ix"][m["skin"]])
    seconds = round(monotonic() - start, 2)
    write(
        out / "bind.json",
        dict(
            travel=travel,
            study=study,
            group=group,
            config=config,
            settings=dict(plan=plan, ridge=ridge),
            inputs=[
                digest(OUT / travel / "travel.json"),
                digest(OUT / study / "jaws.json"),
                digest(OUT / config / "wrap.json"),
            ],
            report=report,
            file=digest(out / "bind.npz"),
            seconds=seconds,
        ),
    )


class Stage:
    def __init__(self, src, tag):
        doc, model = load(src, "bind")
        rec, m = load(tag, "travel")
        parent = read(OUT / valid(doc["travel"]) / "travel.json")
        if (
            doc["inputs"][0] != digest(OUT / doc["travel"] / "travel.json")
            or rec["master"] != parent["master"]
            or rec["host"] != parent["host"]
            or rec["states"] != parent["states"]
            or rec["names"] != parent["names"]
        ):
            raise ValueError("Check master and controls")
        fil = OUT / tag / "operator.npz"
        if digest(fil) != rec["operator"]:
            raise ValueError("Check subdivision operator")
        W = sparse.load_npz(fil)[:, model["indices"]]
        self.op = sparse.block_diag(
            [W, sparse.eye(len(m["tongue"])), sparse.csr_matrix((len(m["teeth"]), 0))],
            format="csr",
        )
        if self.op.shape != (len(m["rest"]), len(model["soft"])):
            raise ValueError("Check binding dimensions")
        self.rec, self.m, self.model = rec, m, model
        self.names = rec["names"]
        self.F = model["coeff"]
        self.src, self.tag = src, tag
        self.level = rec["level"]
        self.doc = doc

    def position(self, i, D=None):
        m = self.m
        d = self.model["dental"]
        v = m["rest"] + m["d"][i]
        j = m["teeth"]
        mask = m["moving"]
        v[j[~mask]] += d[~mask]
        v[j[mask]] += d[mask] @ m["R"][i]
        if D is None:
            D = self.model["shape"]
        a = self.F[i]
        x = a @ D.reshape(len(a), -1)
        v += self.op @ x.reshape(-1, 3)
        return v


def check(tag, src, targets, sweep):
    out = OUT / valid(tag)
    out.mkdir()
    results = {}
    t0 = monotonic()
    for k in targets:
        q = Stage(src, k)
        summary = sample(q.m, q.names, q.position, sweep=sweep)
        counts = numbers(summary)
        print(k, counts, round(monotonic() - t0, 2), flush=True)
        results[k] = dict(
            counts=counts, failures={n: v for n, v in summary.items() if v}
        )
    write(
        out / "score.json",
        dict(
            source=src,
            inputs=digest(OUT / src / "bind.json"),
            sweep=sweep,
            results=results,
            seconds=round(monotonic() - t0, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--travel", default="travel3")
    cli.add_argument("--study", default="bite3")
    cli.add_argument("--group", default="lift14_settled")
    cli.add_argument("--config", default="wrap1")
    cli.add_argument(
        "--plan", choices=["linear", "simple", "pairs", "bones"], default="simple"
    )
    cli.add_argument("--ridge", type=float, default=0.15)
    cli.add_argument("--check")
    cli.add_argument("--targets", nargs="+", default=["travel3"])
    cli.add_argument("--sweep", action="store_true")
    args = vars(cli.parse_args())
    chk, targets, sweep = args.pop("check"), args.pop("targets"), args.pop("sweep")
    if chk:
        check(args["tag"], chk, targets, sweep)
    else:
        run(**args)
