"""Fit pose-specific lips against the recorded plates, then clear the motion.

Tooth placement, arch shape, bone transforms and the identity layer stay fixed.
Repeat with --exposure 0 to ablate the central tooth-visibility observations.
"""

from mouth103 import Problem, OUT, valid, write, identity, Projection, checksum
from harness.lip_exposure import rows
from time import monotonic
from harness.sliding_contact import DrivenBounds
from inspection.arch_contacts import Attachments
from harness.sampled_cut import sampled_cut, buccal_witness
import argparse
import numpy as np


def endpoints(a, *, exposure=4.0, rounds=5, hold=5.0, steps=140):
    plan = {"smile": ["upper"], "aa": ["lower"]}

    def extra(problem, action, c, g, v, p, d):
        return rows(
            problem.surf,
            c.shot,
            g,
            v,
            p,
            d,
            scale=exposure,
            arches=plan.get(action, ()),
        )

    obs = dict(wet=1.65, dry=0.7, profile=0.65, oblique=0.78)
    opt = dict(steps=steps, hold=hold)
    d = np.zeros_like(a.orig)
    chosen = {"pose/" + k + "/1" for k in a.names}
    log = []
    solver = []
    for i in range(rounds + 1):
        print("iteration", i, round(monotonic() - a.start, 2), flush=True)
        eq, stat = a.read(d, extra=extra if exposure else None, **obs)
        log.append(stat)
        if i < rounds:
            d, status = a.optimize(eq, d, **opt)
            solver.append(status)
            failed = a.verify(d, chosen)
            if i + 1 == rounds and failed:
                raise ValueError("Endpoint crossings")
    return d, dict(
        history=log,
        exposure=exposure,
        targets=plan,
        settings=obs,
        options=opt,
        solver=solver,
        collisions=a.trials,
        inputs=a.receipts,
    )


class Check:
    """Project motion-only offsets onto separation constraints on the parent surface.

    A failed interval never changes a fitted endpoint. Subtract the endpoint
    contribution from each bound before solving for the transient fields.
    """

    def __init__(self, a, end, initial=None):
        self.initial = np.zeros_like(end) if initial is None else initial
        self.a = a
        self.end = end
        self.eq = []
        self.ops = []
        self.events = []
        for s in a.stacks:
            D = s.op[:, a.mask]
            tags = {k: j for j, (k, item) in enumerate(s.states)}
            arch = Attachments.from_open(
                s.samples[tags["stock/rest"]],
                s.t,
                s.r,
                s.samples[tags["control/jawOpen"]],
            )
            self.ops.append((D, arch))

    def probe(self, mid, only=None, margin=0.06):
        a = self.a
        d = self.end
        failures = set()
        for (op, arch), s in zip(self.ops, a.stacks):
            delta = np.concatenate([d, mid + self.initial, self.initial])
            fields = (
                op @ delta[:, a.mask].transpose(1, 0, 2).reshape(a.mask.sum(), -1)
            ).reshape(op.shape[0], len(delta), 3)
            count = 0
            pairs = 0
            bad = 0
            zones = {}
            for i, (k, state) in enumerate(s.states):
                if only is not None and k not in only:
                    continue
                w = a.weights(state)
                if not w.any():
                    continue
                u = 4.0 * w * (1.0 - w)
                p = s.samples[i].astype(float)
                v = p.copy()
                v[: len(fields)] += np.einsum(
                    "i,kij->kj", np.r_[w, u], fields[:, : len(w) * 2]
                )
                count += 1
                f = s.tree.pairs(v)
                f = f[arch.keep(f)]
                if not len(f):
                    continue
                if not np.any(u):
                    raise ValueError("Invalid endpoint " + k)
                bad += 1
                failures.add(k)
                pairs += len(f)
                for key, val in arch.groups(f).items():
                    zones[key] = zones.get(key, 0) + val
                parent = (
                    buccal_witness(p, s.t, arch, f) if k in getattr(s, "bad", {}) else p
                )
                driven = p.copy()
                driven[: len(fields)] += np.einsum(
                    "i,kij->kj", w, fields[:, : len(w)]
                ) + np.einsum("i,kij->kj", u, fields[:, len(w) * 2 :])
                self.eq.append(
                    sampled_cut(parent, driven, s.t, f, op, u, margin=margin)
                )
            self.events.append(
                dict(
                    level=s.level, checked=count, bad=bad, pairs=pairs, locations=zones
                )
            )
            print(
                "poses",
                s.level,
                count,
                bad,
                pairs,
                sorted(zones.items(), key=lambda x: -x[1])[:5],
                flush=True,
            )
        return failures

    def fit(self, d, *, steps=170, limit=0.48, smooth=1.2):
        a = self.a
        obj = Projection(
            a.orig,
            a.skin,
            a.mask,
            DrivenBounds.stack(self.eq),
            a.mass,
            smooth=smooth,
            limit=limit,
            penalty=(8.0, 14.0),
        )
        return obj.solve(np.zeros_like(d), iterations=steps, initial=d)


def transit(a, end, margin, *, iterations=9, initial=None):
    motion = Check(a, end, initial)
    d = np.zeros_like(end)
    active = set()
    all_states = True
    solver = []
    for i in range(iterations + 1):
        failures = motion.probe(d, None if all_states else active, margin)
        if not failures:
            if all_states:
                break
            all_states = True
            continue
        active |= failures
        all_states = False
        d, status = motion.fit(d)
        solver.append(status)
        print(i, "time", round(monotonic() - a.start, 2), status, flush=True)
    else:
        raise ValueError("Motion still intersects")
    return d + motion.initial, dict(
        margin=margin, solver=solver, passes=motion.events, affected=sorted(active)
    )


def run(
    tag,
    stack="focus1",
    master="travel1",
    margin=0.055,
    exposure=4.0,
    rounds=5,
    hold=5.0,
    steps=140,
    levels=(0, 1),
    validation=(0, 1, 2),
    dense=None,
):
    out = OUT / valid(tag)
    out.mkdir()
    if (
        not 0 <= exposure <= 10
        or not 1 <= rounds <= 20
        or not 0 < margin <= 1
        or not 0 < hold <= 50
        or not 1 <= steps <= 1000
    ):
        raise ValueError("Fit settings")
    actions = ["smile", "aa"]
    a = Problem(master, stack, actions, levels)
    begin = a.start
    src = identity(master)
    try:
        end, fit = endpoints(
            a, exposure=exposure, rounds=rounds, hold=hold, steps=steps
        )
    finally:
        a.close()
    np.save(out / "field.npy", end)
    write(out / "endpoints.json", fit)
    b = Problem(master, stack, actions, validation)
    try:
        b.render(out, end)
        mid, check = transit(b, end, margin)
        if dense:
            from aperture_paths import Recording

            rows = [Recording(dense, master, t) for t in b.stacks]
            b.close()
            b.stacks = rows
            mid, check["refinement"] = transit(b, end, 0.106, initial=mid)
        sources = {str(s.level): s.receipt for s in b.stacks}
    finally:
        b.close()
    np.save(out / "mid.npy", mid)
    files = {k: checksum(out / k) for k in ("field.npy", "mid.npy", "endpoints.json")}
    seconds = round(monotonic() - begin, 3)
    write(
        out / "fit.json",
        dict(
            parent=src,
            actions=actions,
            stack=stack,
            dense=dense,
            sources=sources,
            levels=levels,
            motion=check,
            files=files,
            seconds=seconds,
        ),
    )
    print(tag, seconds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="travel1")
    cli.add_argument("--stack", default="focus1")
    cli.add_argument("--dense")
    cli.add_argument("--levels", type=int, nargs="+", default=[0, 1])
    cli.add_argument("--validation", type=int, nargs="+", default=[0, 1, 2])
    cli.add_argument("--margin", type=float, default=0.055)
    cli.add_argument("--exposure", type=float, default=4.0)
    cli.add_argument("--rounds", type=int, default=5)
    cli.add_argument("--steps", type=int, default=140)
    cli.add_argument("--hold", type=float, default=5.0)
    run(**vars(cli.parse_args()))
