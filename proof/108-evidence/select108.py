"""Search for a common safe update. Never spend one region's gain on another."""

from time import monotonic
import argparse
import numpy as np
from screens108 import valid, write, digest, ARCH, read, ACTIONS
from step108 import Guard
from local108 import Model, STEP
from bounds108 import interval
from inspection.paired_evidence import refusal
from inspection.tooth_depth import order
from inspect108 import trial
from evidence107 import evidence
from target import HOME
from registered import performance


def identities(model):
    labels = np.zeros(len(model.t), int)
    ids = model.m["part"] == 5
    labels[ids] = order(model.m["rest"], model.t[ids])[0]
    return labels


def rendered(model, pose, view, slot):
    s, labels = model.project(view, pose)
    out = dict(part=s.part, labels=labels, teeth=np.where(s.part == 5, slot[s.hit], 0))
    if view.sign:
        q = view.trace(s.part > 0)
        out["rms"] = float(np.mean(q**2) ** 0.5)
    return out


def counts(obs, prior, test):
    losses = {}
    for i in np.unique(obs.labels):
        if i == 0:
            continue
        region = obs.labels == i
        if region.sum() * STEP**2 < 4.0:
            continue
        losses[str(i)] = float(np.mean(prior[region] == i) - np.mean(test[region] == i))
    for k, n in [("intrusion", "excluded"), ("absent", "n")]:
        a = obs.compare(prior)
        b = obs.compare(test)
        if a[n]:
            losses[k] = (b[k] - a[k]) / a[n]
    return losses


def measure(m, a, p, baseline, slot):
    result = {}
    gains = []
    profile = []
    for k, v in m.views[a].items():
        prior = baseline[k]
        current = rendered(m, p, v, slot)
        reads = interval(v.z, prior, current)
        if v.sign:
            reads["profile"] = [prior["rms"], current["rms"]]
            profile.append(float(prior["rms"] - current["rms"]))
        if a == "smile":
            obs = evidence(m.f.images[k])
            reads["loss"] = counts(obs, prior["teeth"], current["teeth"])
        scores = [z["likely"] for z in reads["regions"].values() if not z["reason"]]
        if scores:
            gains.append(float(np.mean(scores)))
        result[k] = reads
    # Rank only eligible changes. Reward both motion of the external profile
    # and improvement on the interior tissues. Preserve every individual limit.
    merit = (float(np.mean(profile)) if profile else 0.0) + (
        10.0 * float(np.mean(gains)) if gains else 0.0
    )
    return result, merit


def search(
    tag,
    studies,
    base="shade1",
    host="occlude5",
    actions=ACTIONS,
    steps=(1.0, 0.75, 0.5, 0.25, 0.125),
    tolerance=0.008,
    review=None,
):
    tick = monotonic()
    out = ARCH / valid(tag)
    out.mkdir()
    m = Model(base, "travel8")
    guard = Guard(base, [0, 1, 2])
    s = m.s
    slot = identities(m)
    cage = guard.stages[0]
    initial = cage.model["shape"]
    changes = {k: trial(cage, k) for k in studies}
    if not 0 < tolerance <= 0.01 or not all(0 < u <= 1 for u in steps):
        raise ValueError("Check thresholds")
    version = read(HOME / valid(host) / "master.json")
    if version["paired_arch"]["formula"] != digest(ARCH / base / "bind.json"):
        raise ValueError("Check base rig")
    inspector = review(m, version) if review is not None else None
    updates = initial.copy()
    record = {}
    try:
        for a, pose in performance(host, actions, 2):
            ix = np.searchsorted(pose.source_indices, s.m["ix"])
            if not np.array_equal(pose.source_indices[ix], s.m["ix"]):
                raise ValueError("Check host mapping")
            pos = pose.action[ix]
            guard.action(a)
            if pose.sha != version["sha256"]:
                raise ValueError("Changed file")
            baseline = {k: rendered(m, pos, v, slot) for k, v in m.views[a].items()}
            if inspector:
                inspector.start(a, pos, baseline)
            key = s.doc["report"]["channels"].index(["Detail " + a.title()])
            best = 0.0
            result = None
            tested = []
            for name, D in changes.items():
                current = s.names.index("target/" + a)
                if (
                    np.max(abs(np.einsum("i,ijk->jk", s.F[current], D) - D[key]))
                    > 1.0e-8
                ):
                    raise ValueError("States are not independent")
                for u in steps:
                    shift = u * D[key]
                    hits = guard.hits(shift, False)
                    res = dict(study=name, u=u, contacts=hits)
                    tested.append(res)
                    if hits:
                        continue
                    rows, merit = measure(m, a, pos + s.op @ shift, baseline, slot)
                    deny = refusal(rows, tolerance=tolerance, identity=tolerance)
                    if inspector and not deny:
                        issues = inspector.reject(pos + s.op @ shift, slot)
                        deny.extend(issues)
                    res.update(score=merit, refused=deny)
                    if not deny and merit > best:
                        result = dict(test=res, views=rows)
                        best = merit
                        updates[key] = initial[key] + shift
                    if not deny and merit > 0.0:
                        break
            record[a] = dict(choice=result, history=tested)
            print(
                a,
                round(best, 3),
                result["test"] if result else None,
                round(monotonic() - tick, 2),
                flush=True,
            )
    finally:
        guard.close()
        m.close()
    shape = out / "bind.npz"
    np.savez_compressed(shape, **dict(cage.model, shape=updates))
    config = dict(
        candidates={k: digest(ARCH / k / "bind.json") for k in studies},
        base=base,
        host=host,
        sha=version["sha256"],
        inputs=m.seal,
        steps=steps,
        tolerance=tolerance,
        inspection=inspector.seal if inspector else None,
        results=record,
        seconds=round(monotonic() - tick, 2),
    )
    write(
        out / "bind.json",
        dict(
            cage.doc,
            parent=base,
            parent_sha=digest(ARCH / base / "bind.json"),
            file=digest(shape),
            decision=config,
        ),
    )
    print(tag, config["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("studies", nargs="+")
    cli.add_argument("--tolerance", type=float, default=0.008)
    search(**vars(cli.parse_args()))
