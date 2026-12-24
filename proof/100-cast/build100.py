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
    "trunk": (
        "tiles.py normal --views front rear left45 right45 left right",
        "tiles.py pointmap --views front rear left45 right45 left right",
        "contour_layers.py --source guardedeyes --label bounded4 --cache six --weight 1.25 --radius 10 --scale 1.68 --membrane .017 --bend .003 --cap 2.8 --strain .28",
        "shading.py --source bounded4 --label shaded7 --cache strata --show --scale .55 --cavity 51 --area joints --power 1.65 --consensus .84 --tension .052",
        "navel.py --label abdomen --source shaded7 --depth .65 --rim .68 --pinch .14 --mix .87 --register",
        "hinges.py --label peaks --measure",
    ),
    "feet": (
        "finish.py --source abdomen --label levelled --levels 4 --amount 1.18 --fold creaseSafe",
        "soles.py --source levelled --label soles2",
        "distal.py --label moon6 --source levelled --seed soles2 --align",
        "soles.py --source levelled --label soles8 --level 2 --steps 19 --plant 4 --gap 1.65 --margin .12 --desired .51 --anchors moon6 --weight 6.8 --border 2.45 --slope 1.8 --relative --smooth 2.5",
        "foot_layers.py --label plated --levels 4 --dome",
    ),
    "proposals": (
        "prior.py lower lowerBack lowerTurn",
        "anatomical_bank.py --source plated --label public2",
        "anatomical_evidence.py --source plated --label litinput",
        "anatomical_blend.py --label spectrum7 --width 18 --radius 26 --noise .008 --power 1.65 --bias .17 --upper 1.2 --cavity 58",
        "patch_stack.py --label indicated --patch spectrum7 --key supported --index trial",
        "regional_solid.py --label shank",
        "regional_solid.py --label shankGuard --solids shank --width 31 --denoise 5.5 --cap 3.5",
        "patch_stack.py --label united --patch shankGuard --key together --index trial",
        "cartilage.py --label ventricle --search 122",
    ),
    "skin": (
        "patch_stack.py --label atrium --patch ventricle --key estimate --index trial",
        "@balance100.py --source atrium --label balanced --slope .32 --curvature .14",
        "master.py --source balanced --label stonebase --levels 4 --sigma 30 --correctives 95 --strain 38 --reduction taper --clearance",
        "order.py --source stonebase --label stonecage",
        "fold_layer.py --source balanced --label stone --master stonecage --observed peaks --resolution .9 --gain .82 --response 1.24",
        "inspect_master.py --label stone",
    ),
    "articulation": (
        "@combinations100.py --label togetherD --keys jawOpen mouthFunnel noseSneerLeft",
        "@rekey100.py --master stone --layer togetherD --label testedd",
    ),
    "detail": (
        "@micro100.py current --label dermis3 --detail",
        "@surface100.py --label fibres --detail dermis3 --rings --paired 1.15 --prior 1 --pores 1.07",
    ),
    "eyes": (
        "@canthus100.py --label easefit --medial 1 --lateral 1 --margin .75 --follow 1 --admit 0 --lift .8",
        "@iris100.py --label ease --master easefit --wet .65",
    ),
    "eyecheck": (
        "@glance100.py --label ease --level 0",
        "@glance100.py --label ease --level 1",
        "@glance100.py --label ease --level 2",
        "perform.py --label ease --level 0 --full",
        "perform.py --label ease --level 1 --full",
        "perform.py --label ease --level 2 --full",
        "@glance100.py --label ease --level 3",
        "@glance100.py --label ease --level 4",
        "perform.py --label ease --level 3 --full",
        "perform.py --label ease --level 4 --full",
    ),
    "performance": (
        "@targets100.py --label response",
        "@calibrate100.py --label occlusion",
        "@response100.py fit --label acting2 --bite occlusion --regular 3.2 --pairs 4.0 --limit .75",
        "@sculpt_action.py --label action6 --project --radius 14.5 --ridge .038 --amount .98 --depth .72 --spread 4.7",
        "@wrinkle100.py derive --label lines3 --paired --shared .94",
        "@wrinkle100.py install --label fold9 --signals lines3",
    ),
    "performancecheck": (
        "@wrinkle_test.py --label fold9 --level 3",
        "@response100.py review --label fold9 --level 0 --steps 5 --thumb 333",
        "@response100.py review --label fold9 --level 1 --steps 5 --thumb 360",
        "@response100.py review --label fold9 --level 2 --steps 5 --thumb 360",
        "@response100.py review --label fold9 --level 3 --steps 5 --thumb 360",
        "@response100.py review --label fold9 --level 4 --steps 5 --thumb 360",
        "@take_pose100.py --label fold9 --state smile --tag smileline --part face --light 51 --yaw 0 --pitch 0 --size 810",
        "@take_pose100.py --label fold9 --state sad --tag sadline --part face --light 51 --yaw 0 --pitch 0 --size 810",
        "@take_pose100.py --label fold9 --state sad --tag sadcrease --part brow --light -62 --yaw 8 --pitch 2 --size 720",
        "@take_pose100.py --label fold9 --state smile --tag wrinkeye --part eye --light -55 --yaw 22 --pitch 4 --size 678",
    ),
    "rehearsal": (
        "@close_lids.py --master fold9 --label together1",
        "@rehearsal.py --label line2 --master together1",
    ),
    "rehearsalcheck": (
        "@close_test.py --label together1 --level 0 --full --thumb 412",
        "@close_test.py --label together1 --level 1 --full",
        "@close_test.py --label together1 --level 2 --full --thumb 480",
        "@close_test.py --label together1 --level 3 --full",
        "@close_test.py --label together1 --level 4 --full --thumb 480",
        "@screen100.py --label line2 --level 0",
        "@screen100.py --label line2 --level 1",
        "@screen100.py --label line2 --level 2 --movie 630",
        "@screen100.py --label line2 --level 3",
        "@screen100.py --label line2 --level 4",
    ),
    "bearings": ("@bearings100.py --label unseen --level 2",),
    "exercise": (
        "perform.py --label testedd --level 0 --full",
        "perform.py --label testedd --level 1 --full",
        "perform.py --label testedd --level 2 --full",
        "perform.py --label testedd --level 3 --full",
        "perform.py --label testedd --level 4 --full",
        "sweep.py --label stone --level 1",
        "sweep.py --label stone --level 2",
        "sweep.py --label stone --level 3",
        "sweep.py --label stone --level 4 --step 6",
        "plant_check.py --label stone --level 2 --step 1",
        "plant_check.py --label stone --level 4 --step 72",
        "fold_check.py --label stone --level 4",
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
        dest="execute",
        action="store_true",
        help="Write derived files in the selected private study",
    )
    run(**vars(cli.parse_args()))
