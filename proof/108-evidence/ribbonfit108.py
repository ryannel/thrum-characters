"""Learn pair correctives from continuous crossings in the installed Blender file."""

from itertools import combinations
from time import monotonic
import argparse
import numpy as np
from screens108 import OUT, ARCH, valid, digest, write, read
from bind107 import Stage
from trace107 import load
from between108 import check, metric, restrict, Cuts


def columns(coef, names, pairs):
    return np.column_stack(
        [4 * coef[:, names.index([a])] * coef[:, names.index([b])] for a, b in pairs]
    )


class Poses:
    """Measured trial plus the correction, with the old pose available as side evidence."""

    def __init__(self, src, tag, data, ch):
        s = Stage(src, tag)
        self.m, self.op = s.m, s.op
        self.names = [
            "take/" + a + "/" + b + "/" + str(i) for a, b, i in data["samples"]
        ]
        self.tag = tag
        self.weights = ch["coeff"]
        self.p = ch["d"]
        if self.p.shape != (
            len(self.names),
            len(self.m["rest"]),
            3,
        ) or self.weights.shape != (len(self.names), len(s.F.T)):
            raise ValueError("Check evaluated samples")
        self.delta = s.model["shape"]
        self.controls = s.doc["report"]["channels"]

    def change(self, other):
        if self.controls != other.doc["report"]["channels"]:
            nxt = []
            for row in other.doc["report"]["channels"]:
                if row in self.controls:
                    nxt.append(self.weights[:, self.controls.index(row)])
                elif len(row) == 2 and row[0] != row[1]:
                    nxt.append(columns(self.weights, self.controls, [row])[:, 0])
                else:
                    raise ValueError("Check rig vocabulary")
            new = np.column_stack(nxt)
        else:
            new = self.weights
        # The installed parent supplies the actual position before the rig
        # change. Only layers in the local patch move in this comparison.
        self.offset = (
            new @ other.model["shape"].reshape(new.shape[1], -1)
            - self.weights @ self.delta.reshape(len(self.delta), -1)
        ).reshape(len(new), -1, 3)
        self.weights = new
        self.delta = other.model["shape"]

    def position(self, i, D=None):
        x = self.m["rest"] + self.p[i]
        if hasattr(self, "offset"):
            x += self.op @ self.offset[i]
        if D is not None:
            v = np.tensordot(self.weights[i], D - self.delta, axes=(0, 0))
            x += self.op @ v
        return x


def prepare(folder, levels=None):
    f = folder / "samples.json"
    if f.exists():
        d = read(f)
        d["proof"] = digest(f)
        if levels is not None:
            d["levels"] = {str(k): d["levels"][str(k)] for k in levels}
        return d
    raise FileNotFoundError(f)


def run(
    tag,
    cache,
    base="shade1",
    margin=0.025,
    slack=0.0005,
    rounds=10,
    gate=False,
    levels=None,
    candidate=None,
):
    start = monotonic()
    out = ARCH / valid(tag)
    out.mkdir()
    folder = OUT / valid(cache)
    data = prepare(folder, levels)
    src = valid(data["study"])
    if digest(ARCH / src / "bind.json") != data["bind"]:
        raise ValueError("Input rig changed")
    original = src
    src = valid(candidate) if candidate else original
    first = Stage(src, "travel6")
    if candidate:
        ref, model = load(original, "bind")
        if first.doc["inputs"] != ref["inputs"] or any(
            not np.array_equal(model[k], first.model[k])
            for k in ("dental", "indices", "soft")
        ):
            raise ValueError("The subject or rig changed")
    names = first.doc["report"]["channels"]
    tags = [n[0] for n in names if len(n) == 1 and n[0].startswith("Detail ")]
    pairs = [list(e) for e in combinations(tags, 2)]
    F = columns(first.F, names, pairs)
    diag = first.model["shape"]
    prior, orig = load(base, "bind")
    src_names = prior["report"]["channels"]
    if any(n not in names for n in src_names) or not np.array_equal(
        first.model["dental"], orig["dental"]
    ):
        raise ValueError("Changing rig")
    parent = np.zeros_like(diag)
    for k, n in enumerate(src_names):
        parent[names.index(n)] = orig["shape"][k]
    K, _ = metric(first, 10.0, 3.0)
    Y = np.zeros((len(pairs),) + diag.shape[1:])
    failed = {k for row in data["levels"].values() for k in row["failures"]}
    poses = []
    for level, row in data["levels"].items():
        file = folder / ("l" + level + ".npz")
        if (
            digest(file) != row["file"]
            or digest(ARCH / row["source"] / "travel.json") != row["travel"]
        ):
            raise ValueError("Check input series")
        with np.load(file) as ch:
            t = Poses(original, row["source"], data, ch)
        if candidate:
            t.change(first)
        v = columns(t.weights, names, pairs)
        if poses and not np.allclose(v, poses[0].F, atol=0.000001):
            raise ValueError("Mismatched rigs")
        t.F = v
        poses.append(t)
    if candidate:
        failed = {a + "/" + b for a, b, i in data["samples"] if "rest" not in (a, b)}
    active = [
        i for i, (a, b, j) in enumerate(data["samples"]) if j and a + "/" + b in failed
    ]
    if not active or not poses:
        raise ValueError("No failures")
    for a, b in [f.split("/") for f in failed]:
        if "rest" in (a, b):
            raise ValueError("Pair terms cannot address a rest transition")
    print("solving", sorted(failed), len(active), flush=True)
    track = []
    retry = [active] * len(poses)
    solved = False
    for j in range(rounds + 1):
        next_rows = []
        log = {}
        calls = []
        for t, idx in zip(poses, retry, strict=True):
            status, cuts = check(t, idx, t.F, Y, parent, margin)
            log[t.tag] = status
            next_rows.append([t.names.index(n) for n in status])
            calls.extend(cuts)
        tested = sum(map(len, retry))
        entry = dict(tested=tested, cases=log)
        if j == 0 and candidate and calls:
            # Different pair terms have disjoint support on these paths.
            used = {
                tuple(t.names[z].split("/")[1:3])
                for t, rows in zip(poses, next_rows, strict=True)
                for z in rows
            }
            active = [
                i for i, (a, b, k) in enumerate(data["samples"]) if k and (a, b) in used
            ]
        track.append(entry)
        print(
            j,
            [len(z) for z in next_rows],
            tested,
            round(monotonic() - start, 1),
            flush=True,
        )
        if not calls and tested == len(active) * len(poses):
            solved = True
            break
        if j == rounds:
            break
        if calls:
            q = Cuts.stack(calls)
            if np.min(np.max(abs(q.poses), axis=1)) < 1.0e-9:
                raise ValueError("Contact at locked endpoint")
            use = np.flatnonzero(np.max(abs(q.poses), axis=0) > 1.0e-8)
            A = Cuts(q.operator, q.directions, q.poses[:, use], q.floor)
            dz, stats = restrict(A, np.eye(len(use)), K, slack=slack, maxiter=180)
            entry["solve"] = stats
            print(
                "update",
                round(stats["peak"], 4),
                "shortfall",
                round(stats["shortfall"][-1], 5),
                flush=True,
            )
            if stats["peak"] > 3.0:
                break
            Y[use] += dz
            if np.linalg.norm(Y, axis=2).max() > 3.0:
                break
        retry = (
            next_rows
            if calls and j % 4 != 3 and j + 1 < rounds
            else [active] * len(poses)
        )
    channels = names[:]
    U = list(diag.copy())
    weights = list(first.F.T.copy())
    for i, n in enumerate(pairs):
        if np.max(abs(Y[i])) < 1.0e-10:
            continue
        if n in names:
            k = names.index(n)
            if not np.allclose(weights[k], F[:, i], atol=1.0e-8):
                raise ValueError("Driver mismatch")
            U[k] += Y[i]
        else:
            channels.append(n)
            U.append(Y[i])
            weights.append(F[:, i])
    W = np.array(weights).T
    U = np.array(U)
    lock = [
        i
        for i, n in enumerate(first.names)
        if n == "rest" or n.startswith(("target/", "control/", "partial/", "path/"))
    ]
    delta = W @ U.reshape(len(U), -1) - first.F @ diag.reshape(len(diag), -1)
    if (
        np.max(abs(delta[lock])) > 1.0e-7
        or np.max(abs(delta - F @ Y.reshape(len(Y), -1))) > 1.0e-7
    ):
        raise ValueError("Changed protected pose or driver")
    records = dict(
        first.doc,
        parent=src,
        parent_sha=digest(ARCH / src / "bind.json"),
        report=dict(first.doc["report"], channels=channels),
    )
    np.savez_compressed(out / "bind.npz", **dict(first.model, shape=U, coeff=W))
    records["file"] = digest(out / "bind.npz")
    peak = float(np.linalg.norm(Y, axis=2).max())
    records["transition"] = dict(
        base=base,
        base_sha=digest(ARCH / base / "bind.json"),
        peak=peak,
        margin=margin,
        slack=slack,
        cache=cache,
        receipt=data["proof"],
        candidate=candidate,
        levels=list(data["levels"]),
        history=track,
        passed=solved,
        seconds=round(monotonic() - start, 2),
    )
    write(out / "bind.json", records)
    print(tag, solved, round(peak, 4), records["transition"]["seconds"], flush=True)
    if gate and not solved:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("cache")
    cli.add_argument("--levels", nargs="+", type=int)
    cli.add_argument("--margin", type=float, default=0.025)
    cli.add_argument("--slack", type=float, default=0.0005)
    cli.add_argument("--gate", action="store_true")
    cli.add_argument("--candidate")
    run(**vars(cli.parse_args()))
