"""One supervised capture block. Only the pinned clay renders go to the worker.

No automatic rental, generation or retry. The default audits cached inputs.
After a separate explicit lease, use 'stage', then 'measure'. Only generated
vowel edits with a verified receipt on this worker are measured alongside them.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import os
import subprocess as sp
import tarfile
import hashlib
from pathlib import Path
import numpy as np
from cache100 import LEASE, PARENT, digest, valid, read, folder, verify
from synthetic102 import inventory, BASE
from vowels102 import manifest

PINS = PARENT / "h3-turn-models.json"
ROOT = BASE / "sensor1"
PIN = "2b8583246a04e2e46ecad41c0ec7a22b8e60a720d386ddedfb08fecf247a6bbc"
TASKS = ("normal", "pointmap")


def synthetic():
    if digest(ROOT / "shots.json") != PIN:
        raise ValueError("Check byte-identical synthetic replay before staging")
    return inventory("sensor1")


def package(rows):
    # No directory traversal, metadata, project path, private photos or geometry.
    data = BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        for name, row in rows.items():
            raw = (ROOT / valid(name) / "image.png").read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["sha"]:
                raise ValueError("Clay changed")
            p = tarfile.TarInfo(name + "/image.png")
            p.size = len(raw)
            p.mode = 0o600
            archive.addfile(p, BytesIO(raw))
    return data.getvalue()


def check(path, task, sha):
    rec = read(path / (task + ".json"))
    f = path / (task + ".npz")
    if (
        rec["source"] != sha
        or rec["models"] != digest(PINS)
        or digest(f) != rec["data"]
    ):
        raise ValueError("Bad instrument receipt")
    with np.load(f) as fields:
        if set(fields.files) != {task, task + "_flip"}:
            raise ValueError("Need both readings")
        for a in fields.values():
            if a.shape != (1024, 768, 3) or not np.isfinite(a).all():
                raise ValueError("Check measurement")
    return rec


def fetch(conn, remote, name, target, sha, task):
    ssh, scp, h = conn
    path = target / "portrait"
    if not (path / (task + ".json")).is_file():
        temp = path / "partial"
        temp.mkdir(exist_ok=True, parents=True)
        files = [task + ".npz", task + ".json"]
        sp.run(
            scp
            + [h + ":" + remote + "/" + name + "/portrait/" + n for n in files]
            + [str(temp) + "/"],
            check=True,
        )
        check(temp, task, sha)
        for file in files:
            if not (path / file).exists():
                (temp / file).rename(path / file)
            elif digest(temp / file) != digest(path / file):
                raise ValueError("Refusing replacement")
    return check(path, task, sha)


def measure(conn, remote, entries):
    requested = [k + "@" + sha + ":portrait" for k, (target, sha) in entries.items()]
    command = conn[0] + [
        "cd "
        + remote
        + " && env/bin/python -u fields100.py portrait "
        + " ".join(requested)
    ]
    with ThreadPoolExecutor(4) as pool, sp.Popen(
        command, stdout=sp.PIPE, text=True
    ) as p:
        pending = {}
        for line in p.stdout:
            print("worker", line.strip(), flush=True)
            parts = line.strip().split()
            if len(parts) == 3 and parts[0] in entries and parts[1] in TASKS:
                name, task = parts[:2]
                if (name, task) not in pending:
                    pending[name, task] = pool.submit(
                        fetch, conn, remote, name, *entries[name], task
                    )
        for (name, task), job in pending.items():
            rec = job.result()
            print("cached", name, task, rec["seconds"])
        if p.wait():
            raise RuntimeError("Inspect partial results")
    for k, data in entries.items():
        for task in TASKS:
            if (k, task) not in pending:
                fetch(conn, remote, k, *data, task)


def main(action, label=None):
    rows = synthetic()
    plans = manifest()
    if action == "plan":
        print(
            len(rows),
            "controlled observations",
            len(package(rows)),
            "bytes,",
            len(plans),
            "separate edited exposures",
        )
        return
    if action in ("stage", "measure"):
        if os.environ.get("THRUM_OFFLINE") == "1" or not label:
            raise ValueError("Offline or missing lease")
        from lease import connect, REMOTE

        conn = connect(LEASE / valid(label))
        if action == "stage":
            sp.run(
                conn[0] + ["cd " + REMOTE + " && tar -xkf -"],
                input=package(rows),
                check=True,
            )
            print("staged", len(rows))
            return
    entries = {k: (ROOT / k, d["sha"]) for k, d in rows.items()}
    for plan in plans:
        k = plan.label
        if plan.label.startswith(
            "pair_"
        ):  # uncut contact sheets are not single portraits
            continue
        if action == "measure" and not (folder(k) / "receipt.json").is_file():
            print("absent", k)
            continue
        rec = verify(k)
        if label and rec["lease"] != label:
            raise ValueError("Must be on this worker")
        entries[k] = (folder(k), rec["sha"])
    if action == "measure":
        measure(conn, REMOTE, entries)
    if action in ("measure", "audit"):
        for t in TASKS:
            time = sum(
                check(p / "portrait", t, sha)["seconds"] for p, sha in entries.values()
            )
            print(t, len(entries), round(time, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action",
        choices=("plan", "stage", "measure", "audit"),
        default="plan",
        nargs="?",
    )
    cli.add_argument("--label")
    main(**vars(cli.parse_args()))
