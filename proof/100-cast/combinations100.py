"""Constrain the same local correction in all measured expressions that use it."""

import time
import argparse
import numpy as np
from target import HOME, digest, write, read
from perform import actions
from reloaded100 import Readback
from harness.motion_guard import restore, coupled_site


def run(master, source, patch, key, label, keys, levels=3, margin=0.035, iterations=4):
    t0 = time.monotonic()
    out, src, region = [HOME / k for k in (label, source, patch)]
    if src == out or out == region or any(p.parent != HOME for p in (src, out, region)):
        raise ValueError("Use distinct local outputs")
    path = region / (key + ".npz")
    if path.parent != region or read(region / "trial.json")["variants"][key][
        "sha256"
    ] != digest(path):
        raise ValueError("Invalid patch")
    shape = np.load(path)
    body = Readback(src, master, shape, levels)
    ids = shape["idx"]
    fields = dict(np.load(src / "face.npz"))
    if not keys or len(set(keys)) != len(keys) or set(keys) - fields.keys():
        raise ValueError("Check channel names")
    poses = actions()
    poses["seal"] = dict(mouthClose=1, jawOpen=1)
    poses["tongue"] = dict(tongueOut=1, jawOpen=0.68)
    tests = [dict([(k, 1)]) for k in keys]
    for pose in poses.values():
        if any(k in pose for k in keys) and pose not in tests:
            tests.append(pose)
    history = []
    before = {k: fields[k].copy() for k in keys}
    ref = np.zeros((len(keys) * len(ids), 3))
    for step in range(iterations + 1):
        sites = []
        for pose in tests:
            motion = sum(fields[k][ids] * 1000 * w for k, w in pose.items())
            local = body.sites(pose, motion)
            w = [pose.get(k, 0) for k in keys]
            for s in local:
                sites.append(coupled_site(s, w, s.operator @ motion + s.bias))
        corrected, info = restore(
            sites, ref, margin=margin, times=(0.64, 0.8, 0.93, 0.97, 1.0)
        )
        history.append(info)
        print(step, info, flush=True)
        if info["pairs"][0] == 0:
            break
        if step == iterations:
            raise ValueError(f"Unresolved poses after {iterations} updates")
        for k, d in zip(keys, corrected.reshape(len(keys), len(ids), 3)):
            if np.any(d):
                fields[k][ids] += d * 0.001
                body.set_channel(k, fields[k])
    changes = {
        k: float(np.linalg.norm(fields[k] - before[k], axis=1).max() * 1000)
        for k in keys
    }
    if max(changes.values()) > 1:
        raise ValueError(f"Control correction too large {changes}")
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / "face.npz", **fields)
    report = dict(
        source=source,
        controls=digest(src / "face.npz"),
        master=master,
        surface=digest(src / "level0.npz"),
        patch=digest(path),
        poses=tests,
        levels=levels,
        margin=margin,
        records=history,
        peak_mm=changes,
        seconds=round(time.monotonic() - t0, 3),
    )
    write(out / "motion.json", report)
    print(info, changes, report["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="balanced")
    cli.add_argument("--master", default="stonebase")
    cli.add_argument("--label", required=True)
    cli.add_argument("--patch", default="ventricle")
    cli.add_argument("--key", default="estimate")
    cli.add_argument("--keys", nargs="+", required=True)
    cli.add_argument("--levels", type=int, default=3, choices=[1, 2, 3, 4])
    cli.add_argument("--margin", type=float, default=0.035)
    cli.add_argument("--iterations", type=int, default=4)
    run(**vars(cli.parse_args()))
