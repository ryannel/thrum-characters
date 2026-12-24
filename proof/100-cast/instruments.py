"""On the same worker only. No uploading images, no image generation."""

import os
import argparse
import subprocess as sp
from cache100 import RUNS, LEASE, HERE, PARENT, valid, folder, read, verify, digest
from lease import connect, REMOTE

PINS = PARENT / "h3-turn-models.json"


def warm(conn):
    ssh, scp, h = conn
    sp.run(
        scp + [str(HERE / "fields100.py"), str(PINS), h + ":" + REMOTE + "/"],
        check=True,
    )
    sp.run(
        ssh
        + [
            f"cd {REMOTE} && (nohup env/bin/python -u fields100.py setup > optics.log 2>&1 < /dev/null & )"
        ],
        check=True,
    )


def check(label, k):
    rec = verify(k)
    if rec.get("lease") == label:
        return rec
    # Some original Krea portraits were made on the first worker. No uploads
    # here. Only measure bytes already used by an attested edit on this one.
    if read(folder(k) / "plan.json")["model"] == "krea":
        for path in RUNS.glob("*/receipt.json"):
            if read(path).get("lease") != label:
                continue
            plan = read(path.parent / "plan.json")
            if plan["model"] == "h3" and plan["inputs"].get(k) == rec["sha"]:
                verify(path.parent.name)
                return rec
    raise ValueError("Source must still be on this worker")


def fetch(conn, label, kind, k):
    ssh, scp, h = conn
    r = check(label, k)
    target = folder(k) / kind
    target.mkdir(exist_ok=True)
    part = target / "partial"
    part.mkdir(exist_ok=True)
    tasks = (["pose"] if kind != "portrait" else []) + ["normal", "pointmap"]
    for task in tasks:
        files = [task + ".json", task + ".npz"]
        if not (target / files[0]).exists():
            sp.run(
                scp
                + [h + ":" + REMOTE + "/" + k + "/" + kind + "/" + n for n in files]
                + [str(part) + "/"],
                check=True,
            )
            data = read(part / files[0])
            if (
                data["source"] != r["sha"]
                or data["data"] != digest(part / files[1])
                or data["models"] != digest(PINS)
            ):
                raise ValueError("Worker source mismatch")
            for n in reversed(files):
                if not (target / n).exists():
                    (part / n).rename(target / n)
                elif digest(target / n) != digest(part / n):
                    raise ValueError("Different capture")
        data = read(target / files[0])
        if (
            data["source"] != r["sha"]
            or data["data"] != digest(target / files[1])
            or data["models"] != digest(PINS)
        ):
            raise ValueError("Local source mismatch")
        print(k, task, data["seconds"], flush=True)


def main(a):
    label = valid(a.label)
    d = LEASE / label
    conn = connect(d)
    if a.action == "warm":
        return warm(conn)
    ssh, scp, h = conn
    if a.action == "log":
        return sp.run(
            ssh
            + [
                f"cd {REMOTE} && tail -12 optics.log; stat -c '%s %n' weights/*/*.part 2>/dev/null; df -h /root"
            ],
            check=True,
        )
    names = [valid(k) + "@" + check(label, k)["sha"] for k in a.names]
    if not names or len(set(names)) != len(names):
        raise ValueError("Supply unique cameras")
    if a.action == "measure":
        sp.run(
            ssh
            + [
                f"cd {REMOTE} && env/bin/python -u fields100.py "
                + a.kind
                + " "
                + " ".join(names)
            ],
            check=True,
        )
    for k in a.names:
        fetch(conn, label, a.kind, k)


if __name__ == "__main__":
    if os.environ.get("THRUM_OFFLINE") == "1":
        raise SystemExit("Offline")
    cli = argparse.ArgumentParser()
    cli.add_argument("label")
    cli.add_argument("action", choices=("log", "warm", "measure", "fetch"))
    cli.add_argument("names", nargs="*")
    cli.add_argument("--kind", choices=("whole", "portrait", "quick"), default="whole")
    main(cli.parse_args())
