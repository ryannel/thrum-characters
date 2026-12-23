"""Reproduce the registered comparison from approved local inputs only."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from rig import ROOT, CACHE, DEV, digest

HERE = Path(__file__).parent.resolve()
HOLD = ["sanaa", "lev"]
LAYERS = {"groom": "", "swap": "swap", "edited": "edited"}


def call(script, args, **extra):
    target = HERE / script
    cmd = ["node" if target.suffix == ".mjs" else sys.executable, str(target), *args]
    env = dict(os.environ)
    env.update(THRUM_OFFLINE="1", HF_HUB_OFFLINE="1", GROOM_WIND="0")
    env.update(extra)
    subprocess.run(cmd, check=True, env=env, cwd=ROOT)


def style(n, layer):
    if layer == "swap":
        return "mara" if n == "ivar" else "ivar"
    return n if n in DEV else "mara"


def run(n, layer, args):
    start = time.monotonic()
    v = LAYERS[layer]
    out = CACHE / n / v
    options = [n, "--style", style(n, layer), "--variant", v]
    if args.build:
        if layer == "edited":
            call("edit.py", [n])
        else:
            for stage in ["fit", "cards", "publish"]:
                call(stage + ".py", options)
    if not args.audit:
        return
    clips = ["Approach", "Reply"] + (["Pickup"] if n in HOLD else [])
    meta = json.loads((out / "fit.json").read_text())
    if meta["person"] != n or meta["donor"] != style(n, layer):
        raise ValueError(f"{n} wrong study inputs")
    path = out / "roundtrip.glb"
    identity = digest(path)
    call("../84-take/check.mjs", [n], STUDY="93", VARIANT=v, THIRD=str(int(n in HOLD)))
    summary = {}
    for clip, wind in [(c, 0) for c in clips] + [("Approach", s) for s in (-1, 1)]:
        call("audit.py", options, CLIP=clip, GROOM_WIND=str(wind))
        label = clip + (f"-wind{wind:+d}" if wind else "")
        result = json.loads((out / ("motion-" + label + ".json")).read_text())
        summary[label] = result["summary"]
    if digest(path) != identity:
        raise ValueError("File changed during audit")
    report = dict(
        person=n,
        donor=style(n, layer),
        variant=layer,
        glb=identity,
        seconds=round(time.monotonic() - start, 2),
        checks=summary,
    )
    (out / "verified.json").write_text(json.dumps(report, indent=2))
    print("Verified", n, layer, summary, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("people", nargs="+", choices=DEV + HOLD)
    parser.add_argument(
        "--assets", nargs="+", choices=list(LAYERS), default=list(LAYERS)
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Rebuild the specified layers, including the scripted brush demonstration for edited",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Validate every reloaded clip and sample opposing gusts",
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Render all ten views per character from the running local viewer",
    )
    parser.add_argument(
        "--gpu", action="store_true", help="Enable native WebGL for --review"
    )
    a = parser.parse_args()
    if not (a.build or a.audit or a.review):
        parser.error("Choose --build, --audit and/or --review")
    for layer in a.assets:
        for name in a.people:
            run(name, layer, a)
        if a.review:
            call(
                "review.py",
                [*a.people, "--asset", layer, *(["--gpu"] if a.gpu else [])],
            )


if __name__ == "__main__":
    main()
