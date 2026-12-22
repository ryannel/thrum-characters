"""One optional 47.58 MP front measurement in Studio. No colour generation."""
import fcntl
import json
import os
from pathlib import Path
import re
import sys

import h3


def measure(job):
    if (h3.HERE != Path("/root/orla") or Path.cwd() != h3.HERE or os.getenv("THRUM_OFFLINE")
            or not re.fullmatch(r"drive_front_[a-f0-9]{16}", job)):
        raise ValueError("Use the designated online worker with a Detail front")
    task = json.loads(Path(job + ".json").read_bytes())
    spec = task["study"]
    if spec["view"] != "front" or spec["size"] != list(h3.SIZE) or spec["angle"] != [0, 0]:
        raise ValueError("Four offsets require the full Detail front")
    from h3_drive_worker import execute
    from h3_capture_samples import plan, run

    # This subprocess installs the field heads and releases the GPU lock.
    # Its completion marker only covers the standard measurements.
    execute(job, "measure")
    base = h3.HERE / job
    os.environ["HF_HUB_OFFLINE"] = "1"
    with Path("gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = plan(base, h3.digest(base / "image.png"), h3.digest(base / "fields.npz"))
        run(base, spec)
        for name in ("samples.npz", "samples.json"):
            (base / name).hardlink_to(base / "samples" / name)
    print("OFFSETS_FINISHED", flush=True)


if __name__ == "__main__":
    measure(*sys.argv[1:])
