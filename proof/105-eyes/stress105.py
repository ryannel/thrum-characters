"""Cross the two independently fitted heads with an expanded gaze and blink test."""

import argparse
from time import monotonic
from socket105 import ACTORS, OUT, assess, analyze, checksum, state, valid, write
from gaze_matrix import AIMS, EXTREME, LEVELS

ACTIONS = ("rest", "smile", "brow", "aa")


def poses(cfg):
    for act in ACTIONS:
        preset = (
            cfg.get("rest", {}) if act == "rest" else cfg["recipes"][act]["controls"]
        )
        if act != "rest" and (not preset or cfg["recipes"][act].get("rejected")):
            raise ValueError(f"{act} missing")
        for angles, samples in [
            (AIMS, LEVELS),
            (EXTREME, (0.0, 0.5, 0.9, 0.98, 1.0)),
            (((-15, 10), (15, -10)), (0.0, 0.6, 0.9, 1.0)),
        ]:
            for y, p in angles:
                for u in samples:
                    yield act, y, p, u, state(preset, y, p, u)


def run(tag, source="socket6", levels=(0, 1, 2), gate=False):
    if set(levels) - {0, 1, 2, 3} or len(set(levels)) != len(levels):
        raise ValueError("Check detail levels")
    t0 = monotonic()
    out = OUT / valid(tag)
    root = OUT / valid(source)
    out.mkdir()
    pins = {actor: checksum(root / (actor + ".json")) for actor in ACTORS}
    report = {}
    failed = total = 0
    for level in levels:
        for actor in ACTORS:
            begin = monotonic()
            rows = assess(root, actor, True, level, poses)
            if len(rows) != 472:
                raise ValueError("Incomplete pose matrix")
            issues = [
                k
                for k, r in enumerate(rows)
                if r["static"]
                or r["evaluated"]
                or r["leak"]
                or not 0 <= r["rigid_mm"] <= 0.002
                or not 0 <= max(r["interior"].values()) <= 0.002
            ]
            stat = analyze(rows)
            key = actor + str(level)
            report[key] = dict(
                stats=stat, errors=issues, seconds=round(monotonic() - begin, 2)
            )
            write(out / (key + ".json"), dict(**report[key], rows=rows))
            total += len(rows)
            failed += len(issues)
            print(key, stat, len(issues), report[key]["seconds"], flush=True)
    write(
        out / "summary.json",
        dict(
            source=source,
            pins=pins,
            levels=levels,
            report=report,
            failed=failed,
            total=total,
            seconds=round(monotonic() - t0, 2),
        ),
    )
    print(tag, total, failed, round(monotonic() - t0, 2))
    if gate and failed:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source", default="socket6")
    cli.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2])
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
