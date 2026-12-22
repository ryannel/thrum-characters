"""One fixed Orla shot. HM08 supplies the pose, the signed sheet supplies her likeness.

Build the pose locally without the appearance guide. Only these two unchanged
inputs reach the worker. No earlier H3 output contributes to either input.
"""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import hashlib

import h3
from h3_realism import (HOME, REMOTE, LOCKS, native_png, graph_hash, read, rgb_check, locks)

NAME="rig48"
GUIDES=("pose.png","signed.png")
POSE="5f89a24e3c49fb6a4270629af001fe512fbd20d3222b4f66fbd1ce3eb660d18a"
RIG="e3b42ebe3bb8e10fa3979de43c4d865cb5cc25e8b005fe93465f6f104baeffc0"
GRAPH="685af6567264c0085056a41048fd868eae8e9dc820139675930a25ff1f7d408e"
INPUTS={GUIDES[0]:POSE,GUIDES[1]:h3.DESIGN}
PROMPT=(
    "The pose, camera and framing in <Picture 1> are <Subject 1>. The likeness and proportions of "
    "the adult woman in <Picture 2> are <Subject 2>. The target image is a single full-length "
    "colour photograph of this woman for 3D scanning. Transfer <Subject 1> and <Subject 2> "
    "exactly. Hairless scalp, bare brows and lash-free eyelids. Her scan covering is flush, opaque "
    "matte blue pigment fully covering the chest in two round patches and the pelvis in a low "
    "tapered patch, with soft edges. Full-frame camera, 85 mm at f/8, sharp from head to toe. "
    "Broad diffuse daylight from both sides with soft frontal fill. Natural unretouched skin, "
    "matte colour, plain light grey background."
)


def specification():
    return dict(prompt=PROMPT,guides=list(GUIDES),size=list(h3.SIZE),sampler="lcm",seed=h3.SEED,
                source="rig",view="front",angle=[0,0],anchor=h3.DESIGN,pose=POSE)


def inputs():
    """Verify signed state and reproduce the public guide before every transfer."""
    from PIL import Image
    import h3_rig
    from h3_pose_review import layers,study
    sys.path.insert(0,str(h3.HERE.parent/"82-references"))
    try:
        from designs import approved
        spec,raw=approved("orla")
    finally:
        sys.path.pop(0)
    if (spec.get("layout")!="four-view" or spec["sha256"]!=h3.DESIGN
            or h3.digest(Path(h3_rig.__file__))!=RIG):
        raise ValueError("Check signed sheet and rig version")
    grey=layers(study.body(*study.POSES["open"]),study.VIEWS["front"])[1]
    pose=native_png(Image.fromarray(grey))
    folder=HOME/"pose-open"
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    for k,data in zip(GUIDES,(pose,raw),strict=True):
        if hashlib.sha256(data).hexdigest()!=INPUTS[k]:
            raise ValueError("Changed source "+k)
        path=folder/k
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        if path.is_symlink() or h3.digest(path)!=INPUTS[k]:
            raise ValueError("Changed input "+k)
    return [folder/k for k in GUIDES]


def plan():
    locks()
    inputs()
    return dict(calls=1,retries=0,job=NAME,graph=GRAPH,study=specification(),inputs=INPUTS,
                files={**LOCKS,"h3_realism.py":h3.digest(h3.HERE/"h3_realism.py"),
                       "h3_rig_front.py":h3.digest(Path(__file__))})


def submit():
    if h3.HERE!=REMOTE or Path.cwd()!=REMOTE or os.getenv("THRUM_OFFLINE"):
        raise ValueError("Use the designated online worker")
    locks()
    folder=REMOTE/"ComfyUI/input"
    if any(h3.digest(folder/name)!=value for name,value in INPUTS.items()):
        raise ValueError("Wrong pose or likeness")
    with (REMOTE/"gpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dest=REMOTE/NAME
        if dest.exists():
            raise FileExistsError("One submission only")
        from comfy_script import runtime
        runtime.load(h3.SERVER,watch=False,save_script_source=False)
        from comfy_script.runtime.node import nodes
        spec=specification()
        graph=h3.graph(NAME,nodes,spec)
        if graph_hash(graph)!=GRAPH:
            raise ValueError("Different capture graph")
        # No crop. The historical default rectangle was one panel.
        h3.CROP=(0,0,3061,1312)
        h3.render(NAME,graph,spec)
        print("FINISHED",flush=True)


def check(folder):
    plan()
    r=read(folder/"receipt.json")
    graph=read(folder/"graph.json")
    if (r["variant"]!=NAME or r["study"]!=specification() or r["size"]!=list(h3.SIZE)
            or r["design"]!=h3.DESIGN or r["modelLock"]!=LOCKS["h3-models.json"]
            or r["extensions"]!=LOCKS["h3-turn-models.json"] or r["seed"]!=h3.SEED
            or r["crop"]!=[0,0,3061,1312] or r["inputs"]!=INPUTS
            or not math.isfinite(r["seconds"]) or r["seconds"]<=0):
        raise ValueError("Check pose study receipt")
    if (graph_hash(graph)!=GRAPH or h3.digest(folder/"graph.json")!=r["graph"] or
            h3.digest(folder/"image.png")!=r["sha256"] or
            graph["MiniMaxH3ImageConditioning.0"]["inputs"]["prompt"]!=PROMPT):
        raise ValueError("Wrong graph or returned image")
    rgb_check(folder/"image.png")
    return r


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    action=cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan",action="store_true")
    action.add_argument("--render",action="store_true")
    action.add_argument("--check",action="store_true")
    args=cli.parse_args()
    if args.render:
        submit()
    elif args.plan:
        print(json.dumps(plan(),indent=2))
    else:
        print("Verified",NAME,check(HOME/NAME)["sha256"])
