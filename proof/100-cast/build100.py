"""Print or execute stages of the frozen local build in a private study directory.

Inputs: cached observation arrays, registered volume meshes and pinned detectors.
No submission, connection, fetch or lease management command belongs in this file.
"""

import argparse
import os
from pathlib import Path
import json
import re
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCULPT = HERE.parent / "98-sculpt"

# @ denotes a study 100 script. The other executables are shared with study 98.
PHASES = {
    "base": (
        "sheet.py",
        "bind.py",
        "outline.py",
        "hands.py",
        "prior.py body head",
        "relief.py rest maps normals depth",
        "volume.py --size 512",
        "layers.py",
        "continuous.py",
    ),
    "hands": (
        "palms.py --mode cap --label cap",
        "likeness.py --source cap --label lenses",
        "controls.py",
        "facial_volume.py",
        "palms.py --mode cap --label protected --protect",
        "hand_folds.py --label creaseSafe --source protected --level 4",
        "likeness.py --source protected --label aligned",
    ),
    "head": (
        "@ears100.py --label aural --paired",
        "vector_head.py --label concha3 --source protected --lenses aural --weight 0 --steps 11 --levels 2",
        "expression.py --label orbitB --source concha3 --guard --socket --depth 1.03 --clear .74",
        "finish_face.py --source orbitB --label moistB --dental hingeB",
        "guides.py --label traces",
        "flex.py --adaptive --source hingeB --label vent9 --floor .8 --restore .91 --tighten .78",
        "meso.py --source vent9 --label tone --no-warp --axis .84 --other .11 --scale 1.12 --membrane .017 --radius 5.6 --bend .002",
        "nares.py --source tone --label arch",
    ),
    "lids": (
        "eyelids.py --source arch --label baseLid --publish prelid --throat .54 --rounds 12 --floor .56 --ceiling 1.42 --steps 180 --match .055 --pin .039 --edge .04 --raise_mm 1.26 --overlap .18 --seal 3.2 --arc .6 --contact .035 --hardness 280 --dense 1.6 --fan 14.5 --turn 1.10 --slip 0 --envelope .024 --spread .16",
        "corners.py --source prelid --label socket65 --curves traces --medial .364 --open-mm .312 --width .84 --bow .79 --fullness .31",
        "carve.py --source socket65 --curves traces --label planes --lids 1.16 --lower .57 --lips .78 --smile 1.08 --levels 3",
        "@gaze.py --label guardedeyes",
    ),
    "check": (
        "master.py --source guardedeyes --label sight --levels 3 --sigma 30 --correctives 95",
        "perform.py --label sight --level 0 --full",
        "perform.py --label sight --level 1 --full",
        "perform.py --label sight --level 2 --full",
        "perform.py --label sight --level 3 --full",
        "sweep.py --label sight --level 1",
    ),
}


def plan(phases):
    for phase in phases:
        for command in PHASES[phase]:
            name, *args = shlex.split(command)
            folder = HERE if name.startswith("@") else SCULPT
            script = folder / name.removeprefix("@")
            if script.parent != folder or not script.is_file():
                raise ValueError(f"Unknown local stage {name}")
            yield phase, [sys.executable, "-u", str(script.relative_to(ROOT)), *args]


def context(subject):
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", subject):
        raise ValueError("Provide a locked study name")
    cache = ROOT / ".cache/sculpt98"
    home = cache / subject
    if home.is_symlink() or home.resolve().parent != cache.resolve():
        raise ValueError("Pick a private study folder")
    spec = json.loads((home / "subject.json").read_bytes())
    selection = json.loads((home / "selection.json").read_bytes())
    lock = json.loads((home / "lock.json").read_bytes())
    if (
        subject != spec["id"]
        or subject != selection["id"]
        or lock.get("surface") != "complete-rgb-person-v3"
    ):
        raise ValueError(
            "Check input profile. This runner expects a complete RGB capture"
        )
    for group in ("frames", "portraits"):
        for role, job in selection[group].items():
            record = lock[group][role]
            if (record.get("job") if isinstance(record, dict) else record) != job:
                raise ValueError(f"Source changed at {group}/{role}")
    env = dict(
        os.environ,
        THRUM_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        THRUM_SCULPT_SET=subject,
        MPLCONFIGDIR=str(home / "mpl"),
        PYTHONPATH=os.pathsep.join(map(str, (ROOT / "pipeline", SCULPT))),
    )
    return env, lock["fingerprint"]


def run(phases, subject, execute=False):
    commands = list(plan(phases))
    if execute:
        env, lock = context(subject)
        print(f"Offline build for {subject} with lock {lock}", flush=True)
    for phase, cmd in commands:
        print(f"[{phase}] {shlex.join(cmd)}", flush=True)
        if execute:
            start = time.monotonic()
            subprocess.run(cmd, check=True, cwd=ROOT, env=env)
            print(f"{phase} elapsed {time.monotonic() - start:.2f} s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phases", nargs="+", choices=list(PHASES))
    cli.add_argument("--subject", default="nessa")
    cli.add_argument(
        "--run",
        action="store_true",
        help="Write derived files in the selected private study",
    )
    run(**vars(cli.parse_args()))
