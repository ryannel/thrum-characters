"""Pin or replay exact private H3 shots. No rental, inference or downloading."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image

import h3
sys.path.insert(0, str(h3.HERE.parent / "82-references"))
import bank

ROOT = bank.ROOT / ".cache/body83/turn"
INDEX = h3.HERE / "h3-turns.json"
URL = "http://127.0.0.1:5204/references/?person=orla"
NAMES = dict(front="Front", left45="L 45", left="Left", left135="L 135", rear="Rear",
             right135="R 135", right="Right", right45="R 45", high="High", low="Low", sheet="Sheet")
TITLES = {"photo48": "LCM 48 MP", "photo16": "LCM 16 MP",
          "texture16": "Spectral + texture", "spectral16": "Spectral", "euler16": "Euler",
          "tight16": "Flat light + crops", "tight48": "Flat light 48 MP",
          "ink16": "Colour transfers", "flat16": "Flat light", "cast16":"Mannequin + portrait",
          "blank16": "Blank face guide", "pale16":"Pale blue guide"}


def hashes(name, include=None):
    base = ROOT / name
    files = ("image.png", "receipt.json", "graph.json", "guide.png", "fields.json", "fields.npz")
    return {f: h3.digest(base / f) for f in files if f in include} if include else {
        f: h3.digest(base / f) for f in files if (base / f).exists()}


def checked(name, pinned):
    base = ROOT / name
    if hashes(name, pinned) != pinned:
        raise ValueError(f"Restore pinned files from {base}")
    r = bank.read(base / "receipt.json")
    spec = r["study"]
    if (r["variant"] != name or r["sha256"] != pinned["image.png"] or r["graph"] != pinned["graph.json"]
            or r["modelLock"] != h3.digest(h3.HERE / "h3-models.json") or r["seed"] != h3.SEED
            or r["extensions"] != h3.digest(h3.HERE / "h3-turn-models.json") or r["design"] != h3.DESIGN):
        raise ValueError("Mismatched recipe or capture")
    nodes = bank.read(base / "graph.json")
    if spec.get("lora") or any("lora" in v["class_type"].lower() for v in nodes.values()):
        raise ValueError("This study compares the base model only")
    cond, = [v["inputs"] for v in nodes.values() if v["class_type"] == "MiniMaxH3ImageConditioning"]
    guides = [nodes[cond[f"images.image_{i}"][0]]["inputs"]["image"] for i in range(1, len(spec["guides"])+1)]
    if (guides != spec["guides"] or set(r["inputs"]) != set(guides) or
            cond["prompt"] != spec["prompt"] or [cond["width"], cond["height"]] != r["size"] or
            r["size"] != spec["size"] or "vae" not in cond):
        raise ValueError("Check guide order, text and camera")
    for g, sha in r["inputs"].items():
        if g in ("body.png", "portrait.png") and h3.digest(ROOT.parent / "h3" / g) != sha:
            raise ValueError("Restore the original design guides")
        if (g.endswith("_block.png") or spec.get("source")=="form" and g==guides[0]) and pinned.get("guide.png") != sha:
            raise ValueError("Missing or altered camera guide")
    return r


def box_for(im):
    # Used for framing only. Ignore the very faint floor shadow.
    small = im.copy()
    small.thumbnail((1000, 1300))
    arr = np.asarray(small.convert("RGB"), dtype=float)
    mask = ((np.ptp(arr, axis=-1)>24) | (arr.mean(-1)<152)).astype("uint8")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return [0, 0, *im.size]
    i = stats[1:, 4].argmax()+1
    return np.rint(stats[i, :4] * (np.array(im.size*2) / np.array(small.size*2))).astype(int).tolist()


def prepare_frame(cache, name, pin, book):
    base = ROOT / name
    r = checked(name, pin)
    spec = r["study"]
    view = spec["view"]
    with Image.open(base / "image.png") as im:
        if list(im.size) != r["size"] or im.format != "PNG":
            raise ValueError("Mismatched output")
        box = box_for(im) if view != "sheet" else [0, 0, *im.size]
        im.thumbnail((1364, 2046), Image.Resampling.LANCZOS)
        working = im.convert("RGB")
        im.thumbnail((150, 150))
        thumb = bank.image(cache, np.asarray(im.convert("RGB")))
    images = {"colour":cache.blob((base / "image.png").read_bytes(), "png")}
    if "guide.png" in pin:
        images["guide"] = cache.blob((base / "guide.png").read_bytes(), "png")
    frame = dict(images=images, thumb=thumb, box=box, crop=[0,0,*r["size"]], size=r["size"],
                 job=name, study=spec, seconds=r["seconds"], source=r["sha256"],
                 graph=r["graph"], guides=r["inputs"], note=book.get("notes", {}).get(name, "Pending review"))
    if "fields.json" in pin:
        from h3_metrics import channels
        fields = bank.read(base / "fields.json")
        if (fields["image"] != r["sha256"] or fields["sha256"] != pin["fields.npz"] or
                fields["models"] != r["extensions"]):
            raise ValueError("Check field registration")
        with np.load(base / "fields.npz", allow_pickle=False) as arrays:
            channels(cache, frame, working, arrays, fields)
        frame["maps"] = fields["sha256"]
    if name in book.get("eyes", {}):
        frame["focusEyes"] = book["eyes"][name]
    if "guide.png" in pin:
        from h3_metrics import geometry_check
        geometry_check(cache, frame, working, base/"guide.png")
        if spec.get("source")=="form":
            proof=bank.read(h3.HERE/"form-summary.json")["form"]
            mesh=bank.read(bank.REVIEW/(proof["key"]+".json"))
            f=mesh["frames"][NAMES[view]]
            if list(f["angle"])!=spec["angle"] or not f.get("form"):
                raise ValueError("Check assignment of the physical camera")
            for key,channel in (("meshNormal","normal"),("meshDepth","depth"),("meshLabels","labels")):
                images[key]=f["images"][channel]
            frame["mesh"]=proof["mesh"]
    if "angle" in spec:
        from camera_review import compare
        compare(frame, working)
    if "focusEyes" in frame and view == "front":
        from h3_metrics import exposure
        with Image.open(base / "image.png") as original:
            frame["light"] = exposure(original, frame["focusEyes"])
    return frame


def publish(book, only=None):
    cache = bank.Cache(bank.BANK, False)
    updates, frames = {}, {}
    for key, group in book["groups"].items():
        if only and key not in only:
            continue
        selected = {}
        for name in group["jobs"]:
            if name not in frames:
                frames[name] = prepare_frame(cache, name, book["files"][name], book)
            f = frames[name]
            angle = NAMES[f["study"]["view"]]
            if angle in selected:
                raise ValueError("Duplicate view")
            selected[angle] = f
        if group.get("calibrate"):
            from h3_metrics import evaluate
            selected = evaluate(selected)
        role = "h3-" + key
        data = dict(name="orla", role=role, kind="body", h3Study=group["title"], frames=selected,
                    inputs={"seed":h3.SEED, "design":h3.DESIGN}, stats={}, views=list(selected),
                    finding=group.get("finding", "Unapproved reference study"))
        ident = cache.blob(bank.encode(data), "json").split(".")[0]
        updates[role] = dict(title="H3 · " + group["title"], key=ident, views=data["views"], kind="body")
        print(key, ident)
    with bank.updating(bank.REVIEW / "catalog.json") as catalog:
        catalog["orla"].update(updates)
    return updates


def pin(names):
    book = bank.read(INDEX) if INDEX.exists() else {"groups":{}, "files":{}, "eyes":{}, "notes":{}}
    for name in names:
        files = hashes(name)
        if ("fields.json" in files)!=("fields.npz" in files):
            raise ValueError("Finish the map transfer first")
        if "fields.json" in files and bank.read(ROOT/name/"fields.json")["sha256"] != files["fields.npz"]:
            raise ValueError("Verify the complete map transfer before pinning")
        for file, sha in book["files"].get(name, {}).items():
            if sha != files.get(file):
                raise ValueError(f"Refusing replacement of {name}/{file}")
        checked(name, files)
        book["files"][name] = files
        book["groups"].setdefault(name, dict(jobs=[name], title=TITLES.get(name, name.replace("_"," "))))
    h3.write(INDEX, book)
    return book


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pin", nargs="+", help="Register new captures. Defaults to verified replay only.")
    cli.add_argument("--only", nargs="+", help="Rebuild just these groups")
    args = cli.parse_args()
    book = pin(args.pin) if args.pin else bank.read(INDEX)
    publish(book, args.only or args.pin)
