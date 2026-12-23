"""Publish complete fields from one covered exposure in the shared reference viewer."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

from h3_publish import bank, URL
from h3_photo_maps import (PERIMETER, checked_outline, BASE, HERE, OUT, PHOTO, SAMPLES, SIZE, MASK, TRACED, traced, batches, sha,
                           source, read, write_report)
from h3_nano_pair_maps import SIGNED
from depth.section import Portrait
from depth.photo_fields import slopes


def camera():
    return Portrait(**read(HERE/"lens-half.json")["optics"]["camera"]).resample(SIZE[0]/1364)


def slope_display(cache,home,mask):
    value = np.load(home/"depth.npy",mmap_mode="r")
    lens = camera()
    rgb = np.zeros((*mask.shape,3),np.uint8)
    for x,y in batches(mask):
        vec,valid = slopes.directions(value,mask,x,y,lens)
        rgb[y,x] = np.rint((vec+1.)*127.5).clip(0,255).astype("uint8")
        rgb[y[~valid],x[~valid]] = (255,195,77)
    return bank.image(cache,rgb)

TITLES = {"body":"Full frame","basic":"Six close-ups","nested":"28 windows","balanced":"Matched close-ups","context":"Selected torso",
          "adaptive":"Local pattern","traced":"Photo outline","balanced-rim":"Edge estimate","context-rim":"Torso estimate","balanced-broad":"Wide estimate","context-broad":"Wide torso estimate","period":"Depth pattern check"}


def publish(cache,root,mask,key,signal):
    info = read(root/(signal+".json"))
    if (info["image"]!=PHOTO or info["outline"]!=(MASK if key in ("body","basic","nested") else PERIMETER if key in ("traced","adaptive") else TRACED) or info["samples"]!=SAMPLES or
            info["grid"]!=list(SIZE) or info["visible"]!=int(mask.sum()) or
            sha(root/(signal+".npy"))!=info["field"] or sha(root/(signal+"16.png"))!=info["png"]):
        raise ValueError("Check float data and native display")
    value = np.load(root/(signal+".npy"),allow_pickle=False,mmap_mode="r")
    if signal=="normal":
        rgb = np.zeros((*mask.shape,3),np.uint8)
        for x,y in batches(mask):
            rgb[y,x] = np.rint((value[y,x]+1.)*127.5).clip(0,255).astype("uint8")
    elif signal=="depth":
        rgb = np.zeros(mask.shape,np.uint8)
        for x,y in batches(mask):
            rgb[y,x] = np.rint(value[y,x]*650+120).clip(1,255).astype("uint8")
    else:
        raise ValueError("Unknown observation")
    return bank.image(cache,rgb),info


def view(cache,mask,key,signals):
    home = OUT/key
    if key not in ("body","basic","nested"):
        mask = checked_outline() if key in ("traced","adaptive") else traced()
    src = read(HERE/"feather-evidence.json")
    metrics = src["metrics"]
    colour = cache.blob((BASE/"image.png").read_bytes(),"png")
    if colour!=PHOTO+".png" or src["photo"]!=PHOTO:
        raise ValueError("Different source")
    with Image.open(BASE/"image.png") as original:
        thumb = original.convert("RGB")
        thumb.thumbnail((150,150))
    name = TITLES[key]
    layers,stats = {},{}
    for signal in signals:
        root = OUT/{"period":"balanced","adaptive":"traced"}.get(key,key) if signal=="normal" else home
        layers[signal],stats[signal] = publish(cache,root,mask,key,signal)
    if "depth" in signals:
        layers["slope"] = slope_display(cache,home,mask)
    note = {"body":"One body prediction sampled on the original photo grid.",
            "basic":"The torso, face, hands and feet come from the same photo. Watch the change at the wrist.",
            "nested":"28 overlapping windows cover the whole figure. Five other framings stay out of the fit. Compare the fingertips and lids.",
            "balanced":"Match the close views through the head, hands and feet. Follow the photograph into the four gaps between fingers.",
            "balanced-rim":"Optional inference at the upper cover boundaries. Look for a wider ring in place of the thin line.",
            "balanced-broad":"An inferred correction based on the observed change on either side of the upper edges. Check the broader shape.",
            "context-broad":"Test the same wider response on a single torso window. Treat affected directions as inferred.",
            "context-rim":"Test the same correction on the selected torso prediction. Unverified near the boundaries.",
            "adaptive":"The strength of the four-cell pattern is measured locally from translated reads.",
            "traced":"Re-read the original predictions at the outside of the foot and in the gap between the legs. Retain the prior calibrations.",
            "period":"Matched close-ups. The repeated detector pattern is measured on its own grid.",
            "context":"Use the complete upper-body crop that caused the fewest sharp turns across both colour boundaries. The lower cover stays under review."}[key]
    desc = note+" The silhouette comes from the full-size colour reference. The directions use camera right, up and towards the eye. Local cameras use one rotation per window and a gradual change of weight near the frame."
    if "depth" in signals:
        note += " "+dict(body="One depth observation.",basic="Four readings on the full frame.",
                         adaptive="Compare slope repeatability at contours, lids and contacts.",
                         traced="Both fields use the checked colour outline.",
                         period="Subtract just the four-pixel diagonal component in the depth readings.",
                         nested="One scale and offset for each of the 28 depth windows.",
                         balanced="Each depth crop matches the broad shape of the full frame before blending.")[key]
        desc += " "+note.split(". ")[-1]+" Brighter pixels are nearer. Depth slopes measure adjacent photo pixels. Amber marks missing neighbours."
    f = dict(job="feather48",source=PHOTO,graph=src["graph"],maps=stats["normal"]["field"],
             study=dict(view="front",angle=[0,0],source="feather48",sampler=name,prompt=desc,guides=[]),
             images=dict(colour=colour,**layers),thumb=bank.image(cache,np.asarray(thumb)),
             size=list(SIZE),crop=list((0,0,*SIZE)),box=metrics["box"],poseTargets=metrics["targets"],
             focusEyes=metrics["ruler"],seconds=None,note=note)
    row = dict(name="orla",role="h3-geometry",kind="body",h3Study=name,
               geometryStudy=dict(method=name,signed=SIGNED,colour=PHOTO,maps=True),
               views=["Front"],frames=dict(Front=f),inputs=dict(design=src["inputs"]["signed.png"]),
               stats=stats,finding=note)
    return Path(cache.blob(bank.encode(row),"json")).stem


def build(methods,signals):
    cache = bank.Cache(bank.BANK,False)
    mask = source()
    keys = {k:view(cache,mask,k,signals) for k in methods}
    menu = dict(schema=1,source=PHOTO,methods=list(keys.values()))
    index = Path(cache.blob(bank.encode(menu),"json")).stem
    outline = MASK if all(k in ("body","basic","nested") for k in keys) else TRACED
    if all(k in ("traced","adaptive") for k in keys):
        outline = PERIMETER
    return dict(schema=1,photo=PHOTO,outline=outline,menu=index,keys=keys)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = build(("body","basic"),("normal",))
    if args.check:
        if result!=read(HERE/"photo-composites.json")["menus"]["photo-maps-study"]:
            raise ValueError("Changed map comparison")
    else:
        write_report(OUT/"photo-maps-study.json",result)
    print(result)
