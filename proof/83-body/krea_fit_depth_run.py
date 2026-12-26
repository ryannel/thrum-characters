"""Explicit setup of the pinned public depth adapter on the existing fitting worker."""

import os
import subprocess as sp
import sys

from krea_fit import (
    ROOT,
    HERE,
    RATE,
    session,
    confirmed,
    account,
    read,
    encode,
    digest,
    exact,
)

PINS = "8f0712504c40e49f02bc4e893ad59286b262ffe4191cdaf875b191cf542980d3"


def setup(which):
    d = ROOT / "lease"
    if (
        which not in ("models", "serve", "check", "log")
        or os.getenv("THRUM_OFFLINE") == "1"
        or not (d / "billing.json").is_file()
        or (d / "deleted.json").exists()
    ):
        raise ValueError("Check existing online worker")
    pin = HERE / "krea.json"
    if digest(pin) != PINS:
        raise ValueError("Unverified adapter")
    session.ROOT = d
    session.GPU, session.DC, session.LIMIT = "NVIDIA A40", "CA-MTL-1", RATE
    session.MAX_MINUTES = confirmed(d)
    current = session.verify(active=True)
    print(account(), flush=True)
    ssh, scp, host = session.transport(current, d)
    dest = d / "depth-pins.json"
    models = read(pin)
    selected = {
        k: models[k]
        for k in (
            "loras/depth-control-lora.safetensors",
            "custom_nodes/depth/nodes.py",
            "custom_nodes/depth/__init__.py",
        )
    }
    exact(dest, encode(selected), which == "models")
    if which == "models":
        sp.run(scp + [dest, HERE / "krea_fit_worker.py", host + ":./"], check=True)
        cmd = "env/bin/python -u krea_fit_worker.py models"
    elif which == "serve":
        if {p.stem for p in ROOT.glob("*.sent")} != {
            p.stem for p in ROOT.glob("*.history")
        }:
            raise ValueError("Check current samples first")
        cmd = "if ! curl -fsS http://127.0.0.1:8189/system_stats >/dev/null 2>&1; then mkdir -p depth-user depth-temp; nohup env/bin/python -u krea_fit_worker.py serve >depth.log 2>&1 </dev/null & fi; env/bin/python -u krea_fit_worker.py check"
    elif which == "log":
        cmd = "tail -c 880 depth.log | strings"
    else:
        cmd = "env/bin/python -u krea_fit_worker.py check"
    sp.run(ssh + [cmd], check=True)


if __name__ == "__main__":
    (action,) = sys.argv[1:]
    setup(action)
