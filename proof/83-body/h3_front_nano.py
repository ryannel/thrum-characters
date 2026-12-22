"""One pinned, separate Nano Banana check of depth and normals for blend48."""
import argparse
import io
import json
import os
import sys
from pathlib import Path
from PIL import Image

from h3_front_sensor import PHOTO, SOURCE, FOLDER, HERE
sys.path.insert(0,str(HERE.parent/"82-references"))
import capture
from ledger import price

BANK=FOLDER/"google"
FIELDS=("depth","normal")
REQUEST="""Make a technical geometry pass for a 3D modelling team. Use the attached whole-body front image of a fictional adult in opaque blue scan coverings as the exact raster template. Produce one non-photographic data map.
Preserve the complete silhouette, framing, pose and every feature at its original relative pixel coordinates from scalp to soles. Respect the thin background gaps between the fingers, arms, thighs and feet. Keep the opaque blue panels in place. Their colour is a material ID on a continuous surface with zero added thickness. Do not imprint any boundaries from pigment, fabric, freckles or shadows. Keep the covered regions smooth and featureless. Record only the visible surface. Keep facial relief, the lips, eyelids, knuckles and toes distinct.
Single 2:3 map on a uniform black background. No text, picture borders, textures, gradients from lighting or shadows.
"""
ENCODE={
    "depth":"""Return one linear orthographic camera-depth pass in identical R,G,B channels. Shade only by distance to camera. Nearer surfaces are brighter. The middle plane of the torso is gray 128. A surface 25 cm nearer is 240. A surface 25 cm farther is 16. Use this same metric for the entire figure. Preserve discontinuities at overlaps. Output an unlit grayscale depth map.""",
    "normal":"""Return one camera-space unit surface normal pass as false-colour RGB. Use image X right, Y up, Z towards lens. RGB = 127.5 times (1-nx,1+ny,1+nz). Flat front is (128,128,255), left-facing red (255,128,128), right-facing teal (0,128,128), upward green (128,255,128), downward purple (128,0,128). Preserve local slope, including sharp edge transitions. Output an unlit normal map."""
}


def plan():
    src=SOURCE.read_bytes()
    if capture.digest(src)!=PHOTO or capture.MODEL!="gemini-nano-banana-3":
        raise ValueError("Check source or provider")
    data=capture.reference_bytes(src)
    with Image.open(io.BytesIO(data)) as photo:
        if photo.size!=(5632,8448) or len(data)>14_000_000:
            raise ValueError("Check uncropped transfer")
        common=dict(subject="orla",role="front-map-check",model=capture.MODEL,
                    parent=PHOTO,input=capture.digest(data),bytes=len(data),format=photo.format,
                    size=list(photo.size),thinking="high",seed=12345,calls=1,retries=0,
                    config=dict(type="image",mime_type="image/png",image_size="4K",aspect_ratio="2:3"),
                    forecastUSD=.25)
    rows={k:dict(common,attempt=k,prompt=REQUEST+ENCODE[k]) for k in FIELDS}
    pin=capture.digest(json.dumps(rows,sort_keys=True).encode())
    return pin,rows,data


def submit(pin):
    if os.getenv("THRUM_OFFLINE")=="1":
        raise RuntimeError("Offline")
    key,rows,data=plan()
    if key!=pin:
        raise ValueError("Review the current two-call plan")
    if any((BANK/k).exists() for k in FIELDS):
        raise FileExistsError("Never requeue a started comparison")
    # Keep the existing project fence for everyone except the named subject
    # during this expressly requested pair. Restore its exact bytes on exit.
    fence=capture.BANK/"limit-to"
    before=fence.read_bytes() if fence.exists() else None
    if before is not None and before.strip() not in (b"paused",b"orla"):
        raise ValueError("Another cast session is active")
    BANK.mkdir(exist_ok=True,parents=True)
    (BANK/"plan.json").write_text(json.dumps(rows,indent=2))
    (BANK/"reference.bin").write_bytes(data)
    fence.write_bytes(b"orla")
    try:
        for k,r in rows.items():
            try:
                capture.send(BANK/k,r,data)
            except RuntimeError as err:
                # One rejected modality does not give a new attempt on it.
                # Quota, credential, transport or unclassified errors stop both.
                if str(err)!="HTTP 400":
                    raise
                print(k,"not returned. Keep the receipt.",flush=True)
    finally:
        if fence.exists() and fence.read_bytes()==b"orla":
            if before is None:
                fence.unlink()
            else:
                fence.write_bytes(before)


def results():
    pin,rows,data=plan()
    if (json.loads((BANK/"plan.json").read_bytes())!=rows or (BANK/"reference.bin").read_bytes()!=data):
        raise ValueError("Mismatched provider input")
    out={}
    for k,r in rows.items():
        dest=BANK/k
        if not (dest/"submission.json").exists():
            out[k]=dict(status="not-submitted")
            continue
        if json.loads((dest/"submission.json").read_bytes())!=r:
            raise ValueError("Mismatched request")
        ans=json.loads((dest/"outcome.json").read_bytes())
        if ans["status"]=="received":
            if capture.sha(dest/"image.png")!=ans["sha256"] or ans["outputs"]!=1:
                raise ValueError("Changed return")
            with Image.open(dest/"image.png") as image:
                if image.format!="PNG" or list(image.size)!=ans["size"]:
                    raise ValueError("Changed resolution")
        out[k]={s:ans.get(s) for s in ("status","model","seconds","http","sha256","size")}
        out[k]["estimate"]=price(ans["usage"]) if ans.get("usage") else None
    return dict(plan=pin,source=PHOTO,transfer=rows["depth"]["input"],results=out)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--submit",metavar="PLAN_SHA")
    mode.add_argument("--check",action="store_true")
    args=cli.parse_args()
    if args.submit:
        submit(args.submit)
    if args.submit or args.check:
        print(json.dumps(results(),indent=2))
    else:
        pin,rows,_=plan()
        print(json.dumps(rows,indent=2))
        print("Two requests. No retries. Forecast USD 0.50.",pin)
