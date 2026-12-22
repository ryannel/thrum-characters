"""Direct front from one native panel and its face, with the original joint guide."""
import argparse
import fcntl
import hashlib
import math
import os
from pathlib import Path

from PIL import Image

from h3_framed import Front, HOME, h3, read, graph_hash, REMOTE, LOCKS, locks, rgb_check
from h3_focus import TAKES as FOCUS, BOX, PNG, RGB
from h3_realism import native_png

PANEL=(0,0,765,1312)
ORIGINAL="9700e4b0584d307f98462275e015d02625f868b7c94f43975d64f7e7ab21642f"
PNG_PANEL="50acd4f266e3a9993def7bb56c613245597d00f84022e26dd59b9491646d51ec"
DATA="orla-panel.json"


class Single(Front):
    GUIDES=("panel.png","pose.png","detail.png")

    @property
    def INPUTS(self):
        return dict(zip(self.GUIDES,(PNG_PANEL,self.POSE,PNG),strict=True))

    def specification(self):
        return dict(super().specification(),panelBox=list(PANEL),panelPixels=ORIGINAL,
                    faceBox=list(BOX),facePixels=RGB)

    def inputs(self):
        signed,pose,detail=FOCUS["focus"].inputs()
        with Image.open(signed) as sheet:
            panel=sheet.crop(PANEL)
        if (hashlib.sha256(panel.tobytes()).hexdigest()!=ORIGINAL or
                hashlib.sha256(panel.crop(BOX).tobytes()).hexdigest()!=RGB):
            raise ValueError("Restore the approved native front and its face")
        dest=HOME/("inputs-"+self.NAME)
        dest.mkdir(mode=0o700,parents=True,exist_ok=True)
        path=dest/"panel.png"
        if not path.exists():
            with path.open("xb") as f:
                f.write(native_png(panel))
        files=[path,pose,detail]
        if any(p.is_symlink() for p in files) or {p.name:h3.digest(p) for p in files}!=self.INPUTS:
            raise ValueError("Check the two appearance images and pose")
        return files

    def plan(self):
        spec=super().plan()
        base=FOCUS["focus"]
        graph=read(HOME/base.NAME/"graph.json")
        if graph_hash(graph)!=base.GRAPH:
            raise ValueError("Restore the fixed three-picture graph")
        graph["LoadImage.0"]["inputs"]["image"]=self.GUIDES[0]
        graph["MiniMaxH3ImageConditioning.0"]["inputs"]["prompt"]=self.PROMPT
        graph["SaveImage.0"]["inputs"]["filename_prefix"]=self.NAME
        if graph_hash(graph)!=self.GRAPH:
            raise ValueError("Unexpected panel wiring")
        for file in ("h3_exposure.py","h3_focus.py",DATA,"h3_panel.py"):
            spec["files"][file]=h3.digest(h3.HERE/file)
        return spec

    def submit(self):
        if h3.HERE!=REMOTE or Path.cwd()!=REMOTE or os.getenv("THRUM_OFFLINE"):
            raise ValueError("Run on the verified worker only")
        locks()
        if any(h3.digest(REMOTE/"ComfyUI/input"/k)!=v for k,v in self.INPUTS.items()):
            raise ValueError("Check the exact front, pose and face")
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
            h3.CROP=PANEL
            h3.render(self.NAME,graph,spec)
            print("FINISHED",flush=True)

    def check(self,folder):
        self.plan()
        r=read(folder/"receipt.json")
        graph=read(folder/"graph.json")
        expected=dict(variant=self.NAME,study=self.specification(),size=list(h3.SIZE),design=h3.DESIGN,
                      modelLock=LOCKS["h3-models.json"],extensions=LOCKS["h3-turn-models.json"],
                      seed=h3.SEED,crop=list(PANEL),inputs=self.INPUTS,graph=h3.digest(folder/"graph.json"),
                      sha256=h3.digest(folder/"image.png"))
        if (any(r.get(k)!=v for k,v in expected.items()) or not math.isfinite(r["seconds"])
                or r["seconds"]<=0 or graph_hash(graph)!=self.GRAPH
                or graph["MiniMaxH3ImageConditioning.0"]["inputs"]["prompt"]!=self.PROMPT):
            raise ValueError("Check the saved panel, prompt, graph and returned image")
        rgb_check(folder/"image.png")
        return r


record=read(Path(__file__).with_name(DATA))
TAKES={"panel":Single(record["name"],record["graph"],record["prompt"])}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("take",choices=TAKES)
    action=cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--check",action="store_true")
    action.add_argument("--render",action="store_true")
    args=cli.parse_args()
    job=TAKES[args.take]
    if args.render:
        job.submit()
    else:
        print("Verified",job.NAME,job.check(HOME/job.NAME)["sha256"])
