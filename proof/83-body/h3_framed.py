"""Direct stills from the signed Orla sheet with a sparse pose condition.

The signed file comes first. Each approved experiment binds the condition,
seed, wording, output and graph before upload. A fetch never runs a model.
"""
import argparse
from dataclasses import dataclass
import fcntl
import hashlib
import math
import os
from pathlib import Path
import sys

import h3
from h3_realism import (HOME, REMOTE, LOCKS, graph_hash, read, rgb_check, locks)

PROMPT=(
    "The adult woman shown in the four views of <Picture 1> is <Subject 1>. The pose and camera "
    "in <Picture 2> are <Subject 2>. The target image is a single full-length front photograph "
    "of <Subject 1> for 3D scanning. Keep her exact likeness, expression and body proportions. "
    "Use <Subject 2> only for the pose, viewpoint and framing. Both feet are planted apart and "
    "the fingers are spread. Hairless scalp, bare brows and lash-free lids. Both eyes are open "
    "with visible irises, pupils, whites and natural lid folds. Her scan covering is flush, "
    "opaque matte blue pigment fully covering the chest in two round patches and the pelvis in "
    "a low tapered patch, with soft edges. Unretouched matte skin in even, shadowless diffuse "
    "light from all directions. Plain light grey background. Full-frame camera, 85 mm at f/8, "
    "sharp from head to toe."
)
SKELETON="e94e6a842a8743d6076ccd92ee594a1376ae17bb8f9274b32945c5f17dcaf382"


@dataclass(frozen=True)
class Front:
    NAME: str
    GRAPH: str
    PROMPT: str
    POSE: str=SKELETON
    GUIDES=("signed.png","pose.png")
    HOME=HOME
    REMOTE=REMOTE

    @property
    def INPUTS(self):
        return dict(zip(self.GUIDES,(h3.DESIGN,self.POSE),strict=True))

    def specification(self):
        return dict(prompt=self.PROMPT,guides=list(self.GUIDES),size=list(h3.SIZE),sampler="lcm",
                    seed=h3.SEED,source="skeleton",view="front",angle=[0,0],anchor=h3.DESIGN,pose=self.POSE)

    def inputs(self):
        from h3_pose_lines import payload
        sys.path.insert(0,str(h3.HERE.parent/"82-references"))
        try:
            from designs import approved
            spec,raw=approved("orla")
        finally:
            sys.path.pop(0)
        if spec.get("layout")!="four-view" or spec["sha256"]!=h3.DESIGN:
            raise ValueError("Check signed sheet")
        folder=HOME/("inputs-"+self.NAME)
        folder.mkdir(mode=0o700,parents=True,exist_ok=True)
        for k,data in zip(self.GUIDES,(raw,payload()),strict=True):
            path=folder/k
            if hashlib.sha256(data).hexdigest()!=self.INPUTS[k]:
                raise ValueError("Different capture inputs")
            if not path.exists():
                with path.open("xb") as f:
                    f.write(data)
            if path.is_symlink() or h3.digest(path)!=self.INPUTS[k]:
                raise ValueError("Changed file "+k)
        return [folder/k for k in self.GUIDES]

    def plan(self):
        locks()
        self.inputs()
        return dict(calls=1,retries=0,job=self.NAME,graph=self.GRAPH,study=self.specification(),
                    inputs=self.INPUTS,files={**LOCKS,"h3_realism.py":h3.digest(h3.HERE/"h3_realism.py"),
                                              "h3_framed.py":h3.digest(Path(__file__))})

    def submit(self):
        if h3.HERE!=REMOTE or Path.cwd()!=REMOTE or os.getenv("THRUM_OFFLINE"):
            raise ValueError("Use the designated online worker")
        locks()
        if any(h3.digest(REMOTE/"ComfyUI/input"/k)!=v for k,v in self.INPUTS.items()):
            raise ValueError("Wrong pose or likeness")
        with (REMOTE/"gpu.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if (REMOTE/self.NAME).exists():
                raise FileExistsError("One submission only")
            from comfy_script import runtime
            runtime.load(h3.SERVER,watch=False,save_script_source=False)
            from comfy_script.runtime.node import nodes
            spec=self.specification()
            graph=h3.graph(self.NAME,nodes,spec)
            if graph_hash(graph)!=self.GRAPH:
                raise ValueError("Different capture graph")
            h3.CROP=(0,0,3061,1312)
            h3.render(self.NAME,graph,spec)
            print("FINISHED",flush=True)

    def check(self,folder):
        self.plan()
        r=read(folder/"receipt.json")
        graph=read(folder/"graph.json")
        if (r["variant"]!=self.NAME or r["study"]!=self.specification() or r["size"]!=list(h3.SIZE)
                or r["design"]!=h3.DESIGN or r["modelLock"]!=LOCKS["h3-models.json"]
                or r["extensions"]!=LOCKS["h3-turn-models.json"] or r["seed"]!=h3.SEED
                or r["crop"]!=[0,0,3061,1312] or r["inputs"]!=self.INPUTS
                or not math.isfinite(r["seconds"]) or r["seconds"]<=0):
            raise ValueError("Check pose study receipt")
        if (graph_hash(graph)!=self.GRAPH or h3.digest(folder/"graph.json")!=r["graph"] or
                h3.digest(folder/"image.png")!=r["sha256"] or
                graph["MiniMaxH3ImageConditioning.0"]["inputs"]["prompt"]!=self.PROMPT):
            raise ValueError("Wrong graph or returned image")
        rgb_check(folder/"image.png")
        return r


TAKES={"bones":Front("bones48","7260549ba67969d00f1bdc74299298bc3fe62977d40718e5bcdcd770b8de69d2",PROMPT)}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("take",choices=TAKES)
    action=cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan",action="store_true")
    action.add_argument("--render",action="store_true")
    action.add_argument("--check",action="store_true")
    args=cli.parse_args()
    job=TAKES[args.take]
    if args.render:
        job.submit()
    elif args.plan:
        print(job.plan())
    else:
        print("Verified",job.NAME,job.check(HOME/job.NAME)["sha256"])
