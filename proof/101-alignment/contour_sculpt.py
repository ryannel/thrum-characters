"""Fit and install a single identity edit and corrective expression layers.

Work on the development measurements only. The internal checks predict
changes to a sampled stack. Always test actual motion after reloading.
"""

import argparse
from time import monotonic
from target import read, write, HOME, SUBJECT
from cache100 import digest, valid
from archive101 import CACHE
from perform_views import Face
from origin_trace import patches
from outline_run import calibration
from inspection.records import signature, checksum
from harness.contour_fit import targets, weights, active_region, fields, cuts
from oral_stack import Stack
from inspection.contacts import classify, by_type
import numpy as np
from scipy import sparse

from perform import change
from lip_rings import BOOTH
from oral_contact import Guard
from harness.sliding_contact import Bounds, Projection
from interior import components
from conform import islands


from master import axes, write_coords
from canthus100 import shape
from inspect_master import open_file, bpy
from installed import prepare
from slide100 import source, channel
from perform import setup


class Pull:
    def __init__(self, src="teeth2", bench="margin4"):
        valid(src)
        self.book = read(CACHE / valid(bench) / "motion.json")
        if self.book["asset"] != digest(HOME / src / SUBJECT.blend):
            raise ValueError("Check measurement asset")
        meta, self.cal = calibration(self.book["setting"])
        if signature(meta["calibration"]) != self.book["cameras"]:
            raise ValueError("Check cameras")
        self.f = f = Face(src, "angles")
        if self.book["master"] != src or self.book["actor"] != SUBJECT.stem.lower():
            raise ValueError("Check actor and calibrated asset")
        self.regions = patches(f)
        self.names = ["rest", "smile", "bite", "aa", "ee", "labial"]
        m = len(f.rest)
        self.states = {
            k: r["controls"] for k, r in read(f.src / "recipes.json")["actions"].items()
        }
        self.states["rest"] = {}
        self.xyz = {k: change(f.keys, self.states[k]) + f.origin for k in self.names}
        self.x0 = np.array([v[:m] for v in self.xyz.values()])
        u = {k: f.L @ v[:m] for k, v in self.xyz.items()}
        self.drives = targets(self.book, self.cal, self.regions, u)

        b = np.asarray(BOOTH)
        self.mobile = active_region(u["rest"], f.seam)
        self.mass = np.full(m, 0.065)
        self.mass[b[:, 1:10]] = 0.28
        self.mass[b[:, 4:8]] = 1.0
        self.mass[self.regions["nose"]] = 1.0
        q, _, isl = islands()
        self.skin = f.t[f.r == 0]
        self.skin = self.skin[self.mobile[self.skin].any(1)]
        self.hard = f.t[f.r >= 4]
        self.ops = (sparse.eye(m, format="csr"), f.L)
        inner = np.isin(np.arange(m), np.unique(q[isl == 1]))
        joint = np.isin(np.arange(m), b[:, :2])
        self.inside = (inner[self.skin].sum(1) > 1) | (joint[self.skin].sum(1) == 3)

        self.base = u["rest"]
        self.phases = []
        self.rows = []
        self.checks = []

    def desired(self, **kwargs):
        return fields(
            self.base, self.f.seam, self.regions, self.drives, self.names, **kwargs
        )

    def support(self, p):
        return Guard.support(self, p)

    def init_cut(self, goal):
        self.rows = []
        for i, k in enumerate(self.names):
            p = self.xyz[k]
            item = (
                self.support(p)
                .restrict(goal[i, self.mobile], 0.42)
                .combination(np.eye(len(goal))[i])
            )
            self.rows.append(item)
        print("planes", sum(len(c.floor) for c in self.rows), flush=True)

    def verify(self, stack, d, *, only=None):
        """Check candidate positions with one BVH per subdivision.
        Contacts at any sample affect the same editable fields.
        """
        tic = monotonic()
        failures = {}
        count = 0
        op = stack.op[:, self.mobile]
        n = op.shape[0]
        goal = (
            op @ d[:, self.mobile].transpose(1, 0, 2).reshape(self.mobile.sum(), -1)
        ).reshape(n, len(d), 3)
        for i, (name, state) in enumerate(stack.states):
            if only is not None and name not in only:
                continue
            u = weights(self.names, state)
            p = stack.samples[i]
            q = p.astype(float)
            q[:n] += np.einsum("i,kij->kj", u, goal)
            count += 1
            crossed = classify(stack.r, stack.tree.pairs(q))[0]
            if len(crossed):
                failures[name] = by_type(stack.r, crossed)
                self.rows.append(
                    cuts(p.astype(float), stack.t, crossed, op).combination(u)
                )
        if only is not None and count != len(only):
            raise ValueError("Missing selected states")
        info = dict(
            level=stack.level,
            seconds=round(monotonic() - tic, 2),
            checked=count,
            failures=failures,
            receipt=stack.receipt,
        )
        self.checks.append(info)
        print(
            "checked",
            stack.level,
            count,
            info["seconds"],
            "failed",
            len(failures),
            list(failures.items())[:4],
            flush=True,
        )
        return set(failures)

    def project(
        self, goal, initial=None, iters=100, smooth=2.0, limit=0.55, penalty=(8.0, 12.0)
    ):
        t = monotonic()
        q = Projection(
            self.x0,
            self.skin,
            self.mobile,
            Bounds.stack(self.rows),
            self.mass,
            smooth=smooth,
            limit=limit,
            penalty=penalty,
        )
        d, s = q.solve(goal, iterations=iters, initial=initial)
        print("solved", round(monotonic() - t, 2), s, flush=True)
        self.phases.append(s)
        return d


def fitted(a, stacks, goal, *, iters=100, smooth=2.0, limit=0.55, rounds=9):
    if not stacks or not 1 <= rounds <= 20:
        raise ValueError("Check sampling plan")
    a.init_cut(goal)
    failed = set()
    d = None
    for _ in range(rounds):
        d = a.project(goal, d, iters, smooth, limit)
        todo = set()
        # A local rescan may reject. Only a fresh full scan can accept.
        if failed:
            for s in stacks:
                todo.update(a.verify(s, d, only=failed))
        if not todo:
            for s in stacks:
                todo.update(a.verify(s, d))
                if todo:
                    break
        if not todo:
            return d
        failed = todo
    raise ValueError("Contact limit reached")


def attach(bundle, label, d, tick, bench="margin4", options=None):
    kind = "contour"
    cfg, src, out = prepare(bundle.f.src.name, label, kind)
    if not np.isfinite(d).all() or d.shape != bundle.x0.shape:
        raise ValueError("Check rig fields")
    rec = read(src / "recipes.json")
    for key in bundle.names[1:]:
        k = "Detail " + key.title()
        if rec["actions"][key]["controls"].get(k) != 1.0 or any(
            m["controls"].get(k) for name, m in rec["actions"].items() if name != key
        ):
            raise ValueError("Expected distinct poses")

    def add(body):
        keys = body.data.shape_keys
        base = shape(keys.key_blocks[0].data)
        nm = "Corrective " + kind + " rest"
        root = body.shape_key_add(name=nm, from_mix=False)
        if root.name != nm:
            raise ValueError("Duplicate")
        write_coords(root.data, base + axes(d[0] * 0.001))
        root.value = 1.0
        for i, k in enumerate(bundle.names[1:], 1):
            dr = channel(
                body, "Corrective " + kind + " " + k, base + axes((d[i] - d[0]) * 0.001)
            )
            source(dr, "a", keys, "Detail " + k.title())
            dr.expression = "a"
        keys.update_tag()
        body.data.update()
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.update()

    add(bpy.data.objects["Master"])
    target = {a: change(bundle.f.keys, x) for a, x in bundle.states.items()}
    keys = bundle.f.keys
    dims = len(bundle.mobile)
    info = {}
    for i, k in enumerate(bundle.names):
        true = target[k] + bundle.f.origin - bundle.xyz[k]
        info[k] = dict(
            peak=float(np.max(np.linalg.norm(d[i], axis=1))),
            nonlinear=float(np.max(np.abs(d[i] - true[:dims]))),
            rigid=float(np.abs(true[dims:]).max()),
        )
    body, _ = open_file(src)
    add(body)
    out.mkdir()
    bpy.context.preferences.filepaths.save_version = 0
    file = out / SUBJECT.blend
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    sha = digest(file)
    write(out / "master.json", dict(sha256=sha, status="verification"))
    keys, _, _, t, r = setup(out, 0)
    for k, goal in target.items():
        p = change(keys, bundle.states[k])
        u = info.setdefault(k, {})
        u["reloaded"] = float(np.abs(goal - p).max())
        u["hits"] = components(p, t, r)[0]
        print(k, u, flush=True)
        if u["hits"] or u["reloaded"] > 0.002 or u.get("rigid", 0) > 0.002:
            raise ValueError("Check reload")
    np.savez(out / "contour.npz", fields=d, names=np.array(bundle.names))
    stats = dict(
        settings=options,
        checks=bundle.checks,
        drive={".".join(k): v.tolist() for k, v in bundle.drives.items()},
        fields=checksum(out / "contour.npz"),
        parent=src.name,
        prior=cfg["sha256"],
        source=checksum(CACHE / bench / "motion.json"),
        seconds=round(monotonic() - tick, 2),
        actions=info,
        solver=bundle.phases,
    )
    write(out / "master.json", dict(cfg, **{kind: stats, "sha256": sha}))
    write(out / "recipes.json", dict(rec, master=label))
    print(label, stats["seconds"], flush=True)


def run(
    label,
    master="teeth2",
    bench="margin4",
    stack="intact1",
    levels=(0, 1, 2),
    span=1.0,
    length=1.0,
    lift=1.0,
    back=0.98,
    iters=100,
    smooth=2.0,
    limit=0.55,
):
    tick = monotonic()
    if tuple(levels) not in ((0,), (0, 1), (0, 1, 2)) or not 1 <= iters <= 500:
        raise ValueError("Check levels or iterations")
    prepare(master, label, "contour")
    opts = dict(
        stack=stack,
        levels=levels,
        span=span,
        length=length,
        lift=lift,
        back=back,
        iters=iters,
        smooth=smooth,
        limit=limit,
    )
    a = Pull(master, bench)
    stacks = []
    try:
        for i in levels:
            surface = Stack(stack, master, i)
            stacks.append(surface)
            if surface.states != stacks[0].states:
                raise ValueError("Changed poses")
        x = fitted(
            a,
            stacks,
            a.desired(span=span, length=length, lift=lift, back=back),
            iters=iters,
            smooth=smooth,
            limit=limit,
        )
    finally:
        for s in stacks:
            s.close()
    attach(a, label, x, tick, bench, opts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("--master", default="teeth2")
    cli.add_argument("--bench", default="margin4")
    cli.add_argument("--stack", default="intact1")
    cli.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2])
    cli.add_argument("--span", type=float, default=1.0)
    cli.add_argument("--length", type=float, default=1.0)
    cli.add_argument("--lift", type=float, default=1.0)
    cli.add_argument("--back", type=float, default=0.98)
    cli.add_argument("--iters", type=int, default=100)
    cli.add_argument("--smooth", type=float, default=2.0)
    cli.add_argument("--limit", type=float, default=0.55)
    run(**vars(cli.parse_args()))
