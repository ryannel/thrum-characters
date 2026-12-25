"""Fit active projected skin boundaries with fixed cameras and rigid dental geometry."""

from time import monotonic
import argparse
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import spsolve
from local108 import valid, write, digest, Model, STEP, C7
from inspection.visibility import dice
from harness.visible_mouth import Border, Visible
from harness.lid_motion import Planes
from harness.articulated_contact import Cuts, witnesses, restrict
from clear107 import metric
from mouth import GROUPS
from bind107 import Stage
from trace107 import masks, forbidden
from inspection.contacts import Contacts
from data107 import OUT as ARCH


def smooth(s, smooth=52.0, bend=45.0):
    m = s.m
    w = s.model["active"]
    n = len(w)
    rest = m["rest"][:n]
    t = m["tri"]
    tri = t[np.all(t < n, axis=1)]
    e = np.unique(
        np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0
    )
    size = np.clip(np.linalg.norm(rest[e[:, 0]] - rest[e[:, 1]], axis=1), 0.8, 8.0)
    g = sparse.csr_matrix(
        (
            np.tile([1.0, -1.0], len(e)) / np.repeat(size, 2),
            (np.arange(len(e)).repeat(2), e.ravel()),
        ),
        shape=(len(e), n),
    )
    lap = g.T @ g
    A = (
        sparse.diags(1.0 / np.maximum(w, 0.001) ** 2)
        + smooth * lap
        + bend * (lap @ lap)
    )
    return sparse.kron(A, sparse.eye(3), format="csr")


def profile_rows(v, s):
    use, x = v.context(s.part > 0)
    y = np.flatnonzero(use)
    ix = np.floor(x[y]).astype(int)
    if v.sign < 0:
        ix = s.hit.shape[1] - 1 - ix
    # Linearise along the observed silhouette normal. Match all rows
    # in the predeclared band. Substantial slopes near the corners
    # should not turn into large tangential displacements.
    xs = gaussian_filter1d(x[y], 0.65 / STEP, mode="nearest")
    slope = np.gradient(xs)
    norm = np.column_stack([np.full(len(y), v.sign), -slope])
    norm /= np.linalg.norm(norm, axis=1)[:, None]
    distance = (v.edge[y] - x[y]) * STEP
    delta = distance * abs(norm[:, 0])
    pix = y * s.hit.shape[1] + ix
    return pix, norm, delta, np.ones(len(y))


def collect(model, v, s, p, idx, normal, diff, w, delta, step):
    faces = s.hit.ravel()[idx]
    ok = (faces >= 0) & (s.part.ravel()[idx] == 1) & (w > 0)
    if not ok.any():
        return
    tri = model.t[faces[ok]]
    bc = s.bary.reshape(-1, 2)[idx[ok]]
    w3 = np.c_[1.0 - bc.sum(1), bc]
    point = (w3[:, :, None] * p[tri]).sum(1)
    n = len(point)
    B = (
        sparse.csr_matrix(
            (w3.ravel(), tri.ravel(), 3 * np.arange(n + 1)), shape=(n, len(p))
        )
        @ model.op
    )
    J = v.frame.differential(point) * STEP
    vec = np.einsum("ni,nij->nj", normal[ok], J)
    M = Planes(B.shape[1]).matrix(B, vec)
    factor = w[ok] * np.sqrt(STEP)
    target = M @ delta.ravel() + np.clip(diff[ok], -step, step)
    return M.multiply(factor[:, None]).tocsr(), target * factor


def rows(model, action, p, delta, weights, step, omit=(), exposure=None):
    r = []
    stats = {}
    for k, v in model.views[action].items():
        if k in omit:
            continue
        s, lab = model.project(v, p)
        part = (s.hit >= 0) & (s.part == 1)
        inside = np.isin(lab, GROUPS["opening"])
        whole = lab > 0
        frame = Visible(
            s.hit,
            s.bary,
            np.nan_to_num(s.depth, nan=-1.0e4),
            part,
            dict(opening=inside, whole=whole),
        )
        metrics = {
            q: dice(np.isin(lab, codes), v.z[q + "_likely"])
            for q, codes in GROUPS.items()
        }
        if v.sign:
            q = v.trace(s.part > 0)
            metrics.update(
                rms=float((q @ q / len(q)) ** 0.5),
                bias=float(q.mean()),
                peak=float(abs(q).max()),
            )
            if weights["profile"]:
                idx, n, d, w = profile_rows(v, s)
                item = collect(
                    model, v, s, p, idx, n, d, w * weights["profile"], delta, step
                )
                if item is not None:
                    r.append(item)
        stats[k] = metrics
        if exposure is not None:
            r.extend(exposure(model, v, s, lab, p, delta, step, metrics))
        for kind in ("opening", "whole"):
            if not weights[kind] or kind in v.exclude or not v.z[kind + "_core"].any():
                continue
            ref = Border.sample(v.z[kind + "_likely"], STEP)
            src, ix = frame.trace(kind, STEP)
            for u, normal, diff, w in src.pairs(ref):
                item = collect(
                    model,
                    v,
                    s,
                    p,
                    ix[u],
                    normal,
                    diff,
                    w * weights[kind] * np.sqrt(0.5),
                    delta,
                    step,
                )
                if item is not None:
                    r.append(item)
    return r, stats


class Guard:
    def __init__(self, src, levels):
        self.stages = []
        self.trees = []
        for level in levels:
            s = Stage(src, "travel" + str(6 + level))
            if s.level != level:
                raise ValueError("Check pose bank")
            self.stages.append(s)
            self.trees.append(Contacts(s.m["rest"], s.m["tri"]))
        if self.stages[0].level != 0:
            raise ValueError("Need cage for regularisation")
        self.K, _ = metric(self.stages[0], 14.0, 5.0)

    def close(self):
        for tree in self.trees:
            tree.close()

    def action(self, name):
        self.refs = [s.position(s.names.index("target/" + name)) for s in self.stages]
        if self.hits(np.zeros((self.K.shape[0], 3)), False):
            raise ValueError("Check starting pose")

    def hits(self, d, cuts=True, margin=0.055):
        bad = []
        for s, tree, ref in zip(self.stages, self.trees, self.refs, strict=True):
            current = ref + s.op @ d
            pairs = forbidden(tree.pairs(current), masks(s.m))
            if not len(pairs):
                continue
            if not cuts:
                bad.append((s.level, len(pairs)))
                continue
            c = witnesses(
                ref,
                current,
                np.ones(1),
                s.m["tri"],
                pairs,
                s.op,
                margin=margin,
                iterations=9,
            )
            c.floor += c.evaluate(d[None])
            bad.append(c)
        return bad

    def adjust(self, pref, prior):
        D = pref.copy()
        cuts = []
        logs = []
        for i in range(19):
            fresh = self.hits(D)
            if not fresh:
                return D, logs, 1.0
            cuts.extend(fresh)
            hard = Cuts.stack(cuts)
            hard.floor -= hard.evaluate(pref[None])
            patch, err = restrict(hard, np.eye(1), self.K, slack=1.0e-5, maxiter=180)
            D = pref + patch[0]
            logs.append(
                dict(n=len(hard.floor), peak=err["peak"], miss=err["shortfall"][-1])
            )
        for i in range(1, 10):
            a = 0.5**i
            test = (1 - a) * prior + a * D
            if not self.hits(test, False):
                return test, logs, a
        return prior, logs, 0.0


def optimize(model, guard, H, action, options, exposure=None):
    tick = monotonic()
    weights = {k: options[k] for k in ["profile", "opening", "whole"]}
    guard.action(action)
    x = model.geometry(action)[0]
    active = guard.stages[0].model["active"]
    d = np.zeros((len(active), 3))
    log = []
    for j in range(options["rounds"] + 1):
        if hasattr(exposure, "blocks"):
            exposure.blocks.clear()
        eq, stats = rows(
            model,
            action,
            x + model.op @ d,
            d,
            weights,
            options["step"],
            options["omit"],
            exposure,
        )
        if not eq:
            raise ValueError("No targets")
        peak = float(np.linalg.norm(d, axis=1).max())
        entry = dict(scores=stats, peak=peak)
        log.append(entry)
        print(
            action,
            j,
            [round(v["rms"], 2) for v in stats.values() if "rms" in v],
            [
                round(float(np.mean([v[k] for v in stats.values()])), 3)
                for k in ["opening", "lip_band", "enamel"]
            ],
            round(peak, 2),
            round(monotonic() - tick, 2),
            flush=True,
        )
        if j == options["rounds"]:
            break
        J = sparse.vstack([a for a, _ in eq], format="csr")
        rhs = np.concatenate([b for _, b in eq])
        if hasattr(exposure, "solve"):
            chosen = exposure.solve(H * options["hold"], J, rhs).reshape(-1, 3)
        else:
            chosen = spsolve(
                (J.T @ J + H * options["hold"]).tocsc(), J.T @ rhs
            ).reshape(-1, 3)
        chosen[active == 0] = 0
        entry["desired"] = float(np.linalg.norm(chosen, axis=1).max())
        d, contact, factor = guard.adjust(chosen, d)
        entry.update(contact=contact, factor=factor)
    return d, log


def run(
    tag,
    src="shade1",
    actions=("smile", "aa"),
    level=1,
    profile=2.2,
    opening=1.1,
    whole=0.6,
    hold=0.036,
    rounds=5,
    step=2.0,
    omit=(),
    lens=C7,
    exposure=None,
):
    out = ARCH / valid(tag)
    out.mkdir()
    tick = monotonic()
    model = Model(src, "travel" + str(6 + level), lens=lens)
    guard = Guard(src, [0, 1, 2])
    opts = dict(
        profile=profile,
        opening=opening,
        whole=whole,
        hold=hold,
        rounds=rounds,
        step=step,
        omit=omit,
    )
    details = {}
    try:
        H = smooth(guard.stages[0])
        base = guard.stages[0]
        D = base.model["shape"].copy()
        for act in actions:
            d, log = optimize(model, guard, H, act, opts, exposure)
            j = base.doc["report"]["channels"].index(["Detail " + act.title()])
            D[j] += d
            details[act] = log
    finally:
        guard.close()
        model.close()
    np.savez_compressed(out / "bind.npz", **dict(base.model, shape=D))
    revised = dict(
        src=src,
        actions=actions,
        parameters=opts,
        exposure=exposure.settings if exposure else None,
        results=details,
        inputs=model.seal,
        seconds=round(monotonic() - tick, 2),
    )
    write(
        out / "bind.json",
        dict(
            base.doc,
            parent=src,
            parent_sha=digest(ARCH / src / "bind.json"),
            profile=revised,
            file=digest(out / "bind.npz"),
        ),
    )
    print(tag, revised["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--src", default="shade1")
    cli.add_argument("--actions", nargs="+", default=["smile", "aa"])
    cli.add_argument("--omit", nargs="+", default=[])
    for k, v in dict(
        profile=2.2, opening=1.1, whole=0.6, hold=0.036, rounds=5, step=2.0, level=1
    ).items():
        cli.add_argument("--" + k, type=type(v), default=v)
    run(**vars(cli.parse_args()))
