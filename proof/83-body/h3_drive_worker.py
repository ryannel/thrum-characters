"""On the private pod, run one named ComfyScript graph or measure that exact image."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys

import h3


def check_graph(name, plan, nodes):
    spec = plan["study"]
    graph = h3.graph(name, nodes, spec)
    payload = json.dumps(graph, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(payload).hexdigest() != plan["graph"]:
        raise ValueError("ComfyScript produced a different graph. Nothing submitted.")
    return graph


def execute(name, phase):
    if (h3.HERE != Path("/root/orla") or Path.cwd() != h3.HERE or os.getenv("THRUM_OFFLINE")
            or not re.fullmatch(r"drive_[a-z0-9]+_[a-f0-9]{16}", name) or phase not in ("render", "measure", "detail")):
        raise ValueError("Use the designated online worker")
    plan = json.loads(Path(name + ".json").read_bytes())
    if (plan["job"] != name or plan["calls"] != 1 or plan["retries"] != 0
            or any(h3.digest(Path(k)) != v for k, v in plan["files"].items())):
        raise ValueError("Restore the pinned notebook worker")
    spec = plan["study"]
    with Path("drive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dest = Path(name)
        if phase in ("measure", "detail"):
            receipt = json.loads((dest / "receipt.json").read_bytes())
            if (receipt["variant"] != name or receipt["study"] != spec
                    or h3.digest(dest / "image.png") != receipt["sha256"]
                    or (dest / "fields.npz").exists()):
                raise ValueError("Check original photo before measuring")
            sp.run([sys.executable, "-u", "h3_setup.py", "fields"], check=True)
            sp.run([sys.executable, "-u", "h3_fields.py", name], check=True)
            if phase == "detail":
                import h3_sensors
                pins = {f: h3.digest(dest / f) for f in ("image.png", "fields.json", "fields.npz")}
                h3_sensors.worker(h3_sensors.plan(h3.HERE, [name], {name:pins}))
        else:
            if dest.exists():
                raise FileExistsError("Take already started")
            for key in spec["guides"]:
                if (Path(key).name != key or h3.digest(Path("ComfyUI/input") / key) != plan["inputs"][key]):
                    raise ValueError("Unexpected appearance or camera input")
            from comfy_script import runtime
            runtime.load(h3.SERVER, watch=False, save_script_source=False)
            from comfy_script.runtime.node import nodes
            # Each worker process handles one graph. Only independent stills
            # replace the pinned renderer's default before graph and receipt.
            if spec["view"] == "image":
                if type(spec["seed"]) is not int or not 0 <= spec["seed"] < 2**31:
                    raise ValueError("Invalid image seed")
                h3.SEED = spec["seed"]
            graph = check_graph(name, plan, nodes)
            from PIL import Image
            if spec["guides"]:
                with Image.open(Path("ComfyUI/input") / spec["guides"][0]) as body:
                    h3.CROP = (0, 0, *body.size)
            else:
                h3.CROP = None
            h3.render(name, graph, spec)
            if spec["view"] == "image":
                # The pinned character renderer writes Orla's sheet digest by default.
                # Independent stills must only claim the inputs actually supplied.
                receipt = dest / "receipt.json"
                record = json.loads(receipt.read_bytes())
                record["design"] = None
                h3.write(receipt,record)
    print("DRIVE_FINISHED", flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])
