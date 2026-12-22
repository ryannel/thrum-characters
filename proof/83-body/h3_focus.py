"""Give a native crop of the signed sheet one more picture slot.

This is the same appearance twice. Only control graph wiring and the signed
sheet are read locally. Never condition on the result of a previous trial.
"""
import argparse
import hashlib
from pathlib import Path

from PIL import Image

from h3_framed import Front, HOME, h3, read, graph_hash
from h3_exposure import TAKES as CONTROLS
from h3_realism import native_png

CONTROL=CONTROLS["axis"]
BOX=(259,50,515,306)
RGB="d7be357535e2a5e2483974c6dec0438eb53f419cc6a4a100443359a826f9765c"
PNG="69cf86cf0114fb6f9540a7cb11cc9cf7cf1dcc62003ca3ef7466ef8afd5d7ee6"
BINDING="<Picture 3> is a close-up of the same <Subject 1> from <Picture 1>. "


def crop(source):
    if h3.digest(source)!=h3.DESIGN:
        raise ValueError("Restore the approved sheet")
    with Image.open(source) as im:
        if im.mode!="RGB" or im.size!=(3061,1312):
            raise ValueError("Check signed layout")
        face=im.crop(BOX)
    if hashlib.sha256(face.tobytes()).hexdigest()!=RGB:
        raise ValueError("Check the signed face window")
    return native_png(face)


class Focus(Front):
    GUIDES=(*CONTROL.GUIDES,"detail.png")

    @property
    def INPUTS(self):
        return {**CONTROL.INPUTS,"detail.png":PNG}

    def specification(self):
        return dict(super().specification(),faceBox=list(BOX),facePixels=RGB)

    def inputs(self):
        signed,pose=CONTROL.inputs()
        data=crop(signed)
        if hashlib.sha256(data).hexdigest()!=PNG:
            raise ValueError("Changed native encoding")
        folder=HOME/("inputs-"+self.NAME)
        folder.mkdir(mode=0o700,parents=True,exist_ok=True)
        path=folder/"detail.png"
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        if path.is_symlink() or h3.digest(path)!=PNG:
            raise ValueError("Unexpected face guide")
        return [signed,pose,path]

    def plan(self):
        plan=super().plan()
        graph=read(HOME/CONTROL.NAME/"graph.json")
        if graph_hash(graph)!=CONTROL.GRAPH:
            raise ValueError("Check the control graph")
        graph["LoadImage.2"]=dict(class_type="LoadImage",inputs=dict(image="detail.png"))
        cond=graph["MiniMaxH3ImageConditioning.0"]["inputs"]
        cond["images.image_3"]=["LoadImage.2",0]
        cond["prompt"]=self.PROMPT
        graph["SaveImage.0"]["inputs"]["filename_prefix"]=self.NAME
        if graph_hash(graph)!=self.GRAPH:
            raise ValueError("Unexpected face wiring")
        for file in ("h3_exposure.py","h3_focus.py"):
            plan["files"][file]=h3.digest(Path(__file__).with_name(file))
        return plan


PROMPT=CONTROL.PROMPT.replace("The pose and camera",BINDING+"The pose and camera",1)
TAKES={"focus":Focus("focus48","71c30a8bc95dd30b33f19c46ac2c345d382dad13b6d738fec1b87e3093454522",PROMPT)}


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
