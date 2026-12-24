"""Run in process on a prepared worker. No web server, client, polling or install."""

import argparse
import asyncio
import os
import time
import tempfile
from pathlib import Path
from PIL import Image
from cache100 import STORE, HERE, models, write, read, valid, digest
from wire import compile_flow, numeric, node
from schema_check import boot, load


class Events:
    """Only implement the backend's ExecutionServer protocol."""

    client_id = last_node_id = last_prompt_id = None

    def __init__(self):
        self.sockets_metadata = {}

    def send_sync(self, event, data, sid=None):
        if event == "execution_error":
            print(event, data.get("node_id"), data.get("exception_message"))

    def queue_updated(self):
        pass


def pinned(graph, root):
    known = {Path(p).name: (p, pin) for p, (_, pin) in models().items()}
    known.update(
        {
            Path(p).name: (p, d["sha256"])
            for p, d in read(HERE / "geometry-pins.json").items()
        }
    )
    sources = {}
    for item in graph.values():
        for key, value in item["inputs"].items():
            if item["class_type"] == "LoadImage" and key == "image":
                p = root / "input" / value
                sources[value] = digest(p)
            if isinstance(value, str) and value.endswith(".safetensors"):
                rel, pin = known[value]
                if digest(root / "models" / rel) != pin:
                    raise ValueError(f"Different weights at {rel}")
    return sources


def execute(base, root, run, graph, *, cpu=False):
    """Run exactly once into a fresh private directory. Fail closed on reuse."""
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
    )
    graph, ids = numeric(graph)
    inputs = pinned(graph, root)
    run.mkdir(parents=True, exist_ok=False)
    write(run / "graph.json", graph)
    write(run / "inputs.json", inputs)
    nodes, executor, paths = boot(base, root, cpu=cpu)
    output = run / "output"
    output.mkdir()
    paths.set_output_directory(str(output.resolve()))
    asyncio.run(load(base, run, nodes))
    key = digest(run / "graph.json")
    ok, problem, outputs, issues = asyncio.run(
        executor.validate_prompt(key, graph, None)
    )
    required = {
        i
        for i, n in graph.items()
        if n["class_type"] in ("SaveGLB", "ThrumPlate", "ThrumFields")
    }
    if not ok or issues or set(outputs) != required:
        raise ValueError((problem, issues, outputs))
    worker = executor.PromptExecutor(
        Events(),
        cache_type=executor.CacheType.NONE,
        cache_args={"ram": 0, "ram_inactive": 0},
    )
    started = time.monotonic()
    report = worker.execute(graph, key, {}, outputs)
    if not report.success or report.interrupted:
        raise RuntimeError(str(report.status_messages[-1])[:512])
    files = {}
    for k, i in ids.items():
        kind = graph[i]["class_type"]
        if kind not in ("ThrumPlate", "SaveGLB"):
            continue
        entry = report.history_result["outputs"][i]
        [frame] = entry["3d" if kind == "SaveGLB" else "images"]
        file = output / frame["subfolder"] / frame["filename"]
        if not file.resolve().is_relative_to(output.resolve()):
            raise ValueError("Unexpected output directory")
        files[k] = file.relative_to(output).as_posix()
    stats = dict(
        graph=key,
        seconds=round(time.monotonic() - started, 3),
        files=files,
        hashes={
            str(f.relative_to(output)): digest(f)
            for f in output.rglob("*")
            if f.is_file()
        },
    )
    write(run / "finished.json", stats)
    return stats


def replay(run):
    r = read(run / "finished.json")
    if digest(run / "graph.json") != r["graph"] or not r["files"]:
        raise ValueError("Different graph or no outputs")
    for name, value in r["hashes"].items():
        if digest(run / "output" / name) != value:
            raise ValueError(name)
    return r


def smoke(base):
    """Prove LoadImage -> real backend -> plate archive with a synthetic colour ramp."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "input").mkdir()
        ramp = Image.frombytes("RGB", (64, 96), bytes(range(256)) * 72)
        ramp.save(root / "input" / "probe.png")
        g = dict(
            raw=node("LoadImage", image="probe.png"),
            front=node("ThrumPlate", image=["raw", 0], view="front"),
        )
        run = root / "smoke"
        execute(base, root, run, g, cpu=True)
        record = replay(run)
        with Image.open(run / "output" / record["files"]["front"]) as f:
            if f.tobytes() != ramp.tobytes():
                raise RuntimeError("Pixel drift")
        print("Verified 64 x 96 RGB, in process, CPU", record["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--comfy", type=Path, default=STORE / "interfaces/comfy")
    cli.add_argument("--root", type=Path, default=STORE / "inprocess")
    cli.add_argument(
        "--source",
        choices=["references", "prompts", "replay", "sheet"],
        default="references",
    )
    cli.add_argument("--profile", action="store_true")
    cli.add_argument("--turn", action="store_true")
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--verify", type=valid)
    modes.add_argument("--run", type=valid)
    args = cli.parse_args()
    if args.smoke:
        smoke(args.comfy)
    elif args.verify:
        print(replay(args.root / "runs" / args.verify)["files"])
    elif os.environ.get("THRUM_OFFLINE") == "1":
        cli.error("Use --verify for offline replay")
    else:
        if args.source == "sheet":
            if args.turn or args.profile:
                cli.error(
                    "The sheet includes a profile. Review the first view before turning it."
                )
            from character100 import complete

            g = complete()
        else:
            g = compile_flow(args.source, turn=args.turn, profile=args.profile)
        execute(
            args.comfy, args.root.resolve(), args.root.resolve() / "runs" / args.run, g
        )
        print(replay(args.root / "runs" / args.run)["files"])
