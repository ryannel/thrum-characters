"""On the same worker only. No uploading images, no image generation."""

import os
from concurrent.futures import ThreadPoolExecutor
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


def fetch(conn, label, kind, k, task_only=None):
    ssh, scp, h = conn
    r = check(label, k)
    target = folder(k) / kind
    target.mkdir(exist_ok=True)
    part = target / "partial"
    part.mkdir(exist_ok=True)
    tasks = (["pose"] if kind != "portrait" else []) + ["normal", "pointmap"]
    for task in tasks:
        if task_only and task != task_only:
            continue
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
    shots = (
        [(k, a.kind) for k in a.names]
        + [(k, "portrait") for k in a.portraits]
        + [(k, "quick") for k in a.quick]
    )
    modes = dict(shots)
    if not shots or len(modes) != len(shots):
        raise ValueError("Supply unique cameras")
    names = [valid(k) + "@" + check(label, k)["sha"] + ":" + mode for k, mode in shots]
    if a.action == "measure":
        cmd = ssh + [
            f"cd {REMOTE} && env/bin/python -u fields100.py "
            + a.kind
            + " "
            + " ".join(names)
        ]
        # Begin copying each completed file while the next camera is in flight.
        with (
            ThreadPoolExecutor(max_workers=3) as pool,
            sp.Popen(cmd, stdout=sp.PIPE, text=True) as worker,
        ):
            pending = {}
            for line in worker.stdout:
                tokens = line.strip().split()
                print("worker", line.strip(), flush=True)
                if (
                    len(tokens) == 3
                    and tokens[0] in modes
                    and tokens[1] in ("pose", "normal", "pointmap")
                ):
                    k, task, _ = tokens
                    if (k, task) not in pending:
                        pending[k, task] = pool.submit(
                            fetch, conn, label, modes[k], k, task
                        )
            if worker.wait():
                raise RuntimeError(
                    "Sensor stage failed. Retry with same receipt hashes."
                )
            for job in pending.values():
                job.result()
    # Includes rows that the worker skipped because it cached them on an earlier run.
    for k, mode in shots:
        fetch(conn, label, mode, k)


if __name__ == "__main__":
    if os.environ.get("THRUM_OFFLINE") == "1":
        raise SystemExit("Offline")
    cli = argparse.ArgumentParser()
    cli.add_argument("label")
    cli.add_argument("action", choices=("log", "warm", "measure", "fetch"))
    cli.add_argument("names", nargs="*")
    cli.add_argument(
        "--kind", choices=("whole", "portrait", "quick", "motion"), default="whole"
    )
    cli.add_argument("--portraits", nargs="+", default=[])
    cli.add_argument("--quick", nargs="+", default=[])
    main(cli.parse_args())
