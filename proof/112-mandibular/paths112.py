"""Test interactions of one independent control on each actual subdivision."""

import argparse
from time import monotonic
from origin112 import OUT, valid, write, digest
from bind107 import Stage
from resolution import Evaluator
from target import HOME
from cache100 import read


def run(tag, masters, control="tongueOut", gate=False):
    out = OUT / valid(tag)
    out.mkdir()
    t = monotonic()
    report = {}
    failed = 0
    prefix = "path/" + valid(control.lower()) + "/"
    for master in masters:
        meta = read(HOME / valid(master) / "master.json")
        source = meta["paired_arch"]["study"]
        s = Stage(source, "travel6")
        names = [k for k in s.names if k.lower().startswith(prefix)]
        if len(names) < 20:
            raise ValueError("Insufficient sampling")
        states = [s.rec["states"][k]["controls"] for k in names]
        x = Evaluator(master)
        if x.sha != meta["sha256"]:
            raise ValueError("Stale capture")
        row = report[master] = dict(
            asset=x.sha, curve=dict(zip(names, states, strict=True)), levels={}
        )
        try:
            for level in (0, 1, 2):
                x.select(level)
                earlier = None
                failures = {}
                for name, state in zip(names, states, strict=True):
                    result, p, _ = x.evaluate(state, previous=earlier)
                    earlier = p
                    counts = {k: r["count"] for k, r in result["paths"].items()}
                    if max(counts.values()):
                        failed += 1
                        failures[name] = result
                        print(master, level, name, counts, flush=True)
                row["levels"][level] = dict(count=len(names), failures=failures)
                print(
                    master,
                    level,
                    len(names),
                    len(failures),
                    round(monotonic() - t, 2),
                    flush=True,
                )
        finally:
            x.close()
    secs = round(monotonic() - t, 2)
    write(
        out / "control.json",
        dict(control=control, cases=report, failed=failed, seconds=secs),
    )
    print(tag, secs, failed)
    if gate and failed:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("masters", nargs="+")
    cli.add_argument("--control", default="tongueOut")
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
