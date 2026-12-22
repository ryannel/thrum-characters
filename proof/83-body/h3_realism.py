"""Orla's source-photo control. One covered front, two views of its pixels.

Host commands only prepare and verify local inputs. An explicit --render on
the authorised worker submits a single H3 Image graph with no retries.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import zlib

from PIL import Image

import h3

NAME="realism48"
GUIDES=("blend48.png","features.png")
SOURCE="e1ecf502d168e24dd19a8a085963e5971d4d2984b7d27353f51ab8a95bbd70b9"
FACE=(2316,176,3340,1456)
FACE_PIXELS="df0761b8f0c1131c2044686f369c97f229148d49cb4c099e4ada5f4ac03ffa10"
LOCKS={
    "h3.py":"9289f42f1b8fdf8c577edc25a024cff448a5354f7de7ef06367034e8c8ee15a1",
    "h3-models.json":"4a407dfa15648b379c9d8f89e852dc31d2c50fc5739028c3ddf78283c3dfdf3d",
    "h3-turn-models.json":"9bfc2d9e66a23e07bd9c2deb46f6299d682fe25103e2368d1098a219d8b654a7",
}
BANK=h3.HERE.parents[1]/".cache/body83"
ORIGINAL=BANK/"turn/blend48"
HOME=BANK/"realism"
REMOTE=Path("/root/orla")
PROMPT=(
    "The 26-year-old woman in <Picture 1> is <Subject 1>. "
    "<Picture 2> shows the face of <Subject 1> at the original scale. "
    "The target image is a single unretouched full-length colour photograph of <Subject 1>, "
    "seen straight on from crown to toes, in exactly the framing and pose of <Picture 1>. "
    "<Subject 1> is partially preserved. Keep her identity, age, expression, hairless scalp and face, "
    "athletic build, proportions and outline. Keep the same open palms, separate fingers and gaps "
    "between the limbs. The opaque matte blue pigment fully covering her chest, pelvis and seat "
    "has the exact shape and placement in <Picture 1>, flush with the skin through its soft edges. "
    "Use <Picture 2> for her facial proportions, the shape of the open eyes, bare pink lid margins, "
    "freckle placement and slight closed smile. Change only the surface detail and illumination. "
    "A close look reveals the fine texture of young adult skin. Tiny irregular pores are most visible "
    "beside the nose and on the inner cheeks. Delicate short creases under the lower lids, fine folds "
    "at the mouth corners and faint broken lines across the forehead follow her expression. "
    "Natural variation in the pink of the cheeks and knuckles shows through the freckles. "
    "Fine palm lines, fingertip pads and shallow creases at the joints resolve clearly. "
    "The entire figure is in focus in a neutral studio with even cross-polarised diffuse light, "
    "balanced from all sides and filled below the chin. The matte skin has even exposure without "
    "glare. The plain off-white backdrop and floor are evenly lit."
)


def specification():
    return dict(prompt=PROMPT,guides=list(GUIDES),size=list(h3.SIZE),sampler="lcm",seed=h3.EDIT_SEED,
        source="direct",view="front",angle=[0,0],anchor=SOURCE,faceBox=list(FACE),facePixels=FACE_PIXELS)


def read(path):
    return json.loads(path.read_bytes())


def rgb_check(path):
    with Image.open(path) as im:
        if im.mode!="RGB" or im.size!=h3.SIZE or im.format!="PNG":
            raise ValueError("Expected the complete lossless RGB frame")
        im.verify()


def native_png(im):
    """Uncompressed RGB PNG. Stable bytes across controller and worker zlib builds."""
    if im.mode!="RGB":
        raise ValueError("RGB channels required")
    def chunk(tag,body):
        return struct.pack(">I",len(body))+tag+body+struct.pack(">I",zlib.crc32(tag+body))
    stride=3*im.width
    rgb=im.tobytes()
    data=b"".join(b"\0"+rgb[i:i+stride] for i in range(0,len(rgb),stride))
    stream=bytearray(b"\x78\x01")
    for i in range(0,len(data),65535):
        part=data[i:i+65535]
        stream.extend(struct.pack("<BHH",i+len(part)==len(data),len(part),65535-len(part)))
        stream.extend(part)
    stream.extend(struct.pack(">I",zlib.adler32(data)))
    header=struct.pack(">IIBBBBB",*im.size,8,2,0,0,0)
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",header)+chunk(b"IDAT",bytes(stream))+chunk(b"IEND",b"")


def condition(path):
    """No resampling. The exact pixels are pinned independently of PNG compression."""
    if h3.digest(path)!=SOURCE:
        raise ValueError("Restore the selected covered front")
    rgb_check(path)
    with Image.open(path) as im:
        face=im.crop(FACE)
    if face.size!=(1024,1280) or hashlib.sha256(face.tobytes()).hexdigest()!=FACE_PIXELS:
        raise ValueError("Changed native face crop")
    return native_png(face)


def locks():
    if any(h3.digest(h3.HERE/f)!=v for f,v in LOCKS.items()):
        raise ValueError("Changed model lock or ComfyScript graph builder")


def graph_hash(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def expected():
    """Start from the recorded control graph. The original seed belongs to the source."""
    data=read(ORIGINAL/"graph.json")
    data["LoadImage.0"]["inputs"]["image"]=GUIDES[0]
    data["LoadImage.1"]=dict(class_type="LoadImage",inputs=dict(image=GUIDES[1]))
    condition=data["MiniMaxH3ImageConditioning.0"]["inputs"]
    condition.update({"images.image_2":["LoadImage.1",0],"prompt":PROMPT})
    data["SaveImage.0"]["inputs"]["filename_prefix"]=NAME
    data["RandomNoise.0"]["inputs"]["noise_seed"]=h3.EDIT_SEED
    return data


GRAPH="996758cb57ab0ae64b51216df77f11aa519931ac8ce957a3eaf425c0a64c9ed2"


def plan():
    locks()
    book=read(h3.HERE/"h3-turns.json")["files"]["blend48"]
    if any(h3.digest(ORIGINAL/f)!=book[f] for f in ("image.png","receipt.json","graph.json")):
        raise ValueError("Check original receipt")
    source=read(ORIGINAL/"receipt.json")
    if (source["inputs"]!={"portrait.png":h3.PORTRAIT} or source["seed"]==h3.EDIT_SEED
            or source["sha256"]!=SOURCE or source["study"]["view"]!="front"):
        raise ValueError("Unexpected capture lineage")
    condition(ORIGINAL/"image.png")
    if graph_hash(expected())!=GRAPH:
        raise ValueError("Mismatched planned graph")
    return dict(calls=1,retries=0,job=NAME,study=specification(),graph=GRAPH,
                files={**LOCKS,"h3_realism.py":h3.digest(Path(__file__))})


def submit():
    if h3.HERE!=REMOTE or Path.cwd()!=REMOTE or os.getenv("THRUM_OFFLINE"):
        raise ValueError("Use the designated online worker")
    locks()
    with (REMOTE/"gpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dest=REMOTE/NAME
        if dest.exists():
            raise FileExistsError("One submission only")
        files=REMOTE/"ComfyUI/input"
        guide=files/GUIDES[1]
        pixels=condition(files/GUIDES[0])
        with guide.open("xb") as out:
            out.write(pixels)
        with Image.open(guide) as im:
            if hashlib.sha256(im.tobytes()).hexdigest()!=FACE_PIXELS:
                raise ValueError("Changed conditioning pixels")
        from comfy_script import runtime
        runtime.load(h3.SERVER,watch=False,save_script_source=False)
        from comfy_script.runtime.node import nodes
        spec=specification()
        graph=h3.graph(NAME,nodes,spec)
        if graph_hash(graph)!=GRAPH:
            raise ValueError("Not the planned graph")
        # The legacy helper's default rectangle describes the historical clothed
        # panel. Here the primary condition covers the complete saved frame.
        h3.CROP=(0,0,*h3.SIZE)
        h3.render(NAME,graph,spec)
        with Image.open(dest/"image.png") as original:
            preview=original.copy()
            face=original.crop((1792,0,3840,2048))
            preview.thumbnail((800,1200),Image.Resampling.LANCZOS)
            face.thumbnail((1024,1024),Image.Resampling.LANCZOS)
            preview.save(dest/"preview.png")
            face.save(dest/"face.png")
        print("FINISHED",flush=True)


def check(folder):
    plan()
    r=read(folder/"receipt.json")
    graph=read(folder/"graph.json")
    if (r["variant"]!=NAME or r["study"]!=specification() or r["size"]!=list(h3.SIZE)
            or r["design"]!=h3.DESIGN or r["modelLock"]!=LOCKS["h3-models.json"]
            or r["extensions"]!=LOCKS["h3-turn-models.json"] or r["seed"]!=h3.EDIT_SEED
            or r["crop"]!=[0,0,*h3.SIZE]
            or r["inputs"]!={GUIDES[0]:SOURCE,GUIDES[1]:hashlib.sha256(condition(ORIGINAL/"image.png")).hexdigest()}
            or not math.isfinite(r["seconds"]) or r["seconds"]<=0):
        raise ValueError("Wrong render or receipt")
    if (graph_hash(graph)!=GRAPH or graph!=expected() or h3.digest(folder/"graph.json")!=r["graph"]
            or h3.digest(folder/"image.png")!=r["sha256"]):
        raise ValueError("Mismatched graph or image")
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
