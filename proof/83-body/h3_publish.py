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
            or r["modelLock"] != h3.digest(h3.HERE / "h3-models.json") or r["seed"] != h3.job_seed(spec)
            or r["extensions"] != h3.digest(h3.HERE / "h3-turn-models.json") or r["design"] != h3.DESIGN):
        raise ValueError("Mismatched recipe or capture")
    if "origin" in r:
        from h3_panels import bounds,extract
        origin=r["origin"]
        sheet=origin["sheet"]
        if not sheet.isalnum() or name!=sheet+"_"+spec["view"] or sheet==name:
            raise ValueError("Invalid panel linkage")
        src=checked(sheet,bank.read(INDEX)["files"][sheet])
        layout=src["study"]["layout"]
        if (src["graph"]!=r["graph"] or src["sha256"]!=origin["pixels"] or r["inputs"]!=src["inputs"]
                or src["study"]["prompt"]!=spec["prompt"] or spec["source"]!=src["study"]["source"]
                or spec["guides"]!=src["study"]["guides"] or spec["sampler"]!=src["study"]["sampler"]):
            raise ValueError("Changed sheet or source")
        with Image.open(ROOT/sheet/"image.png") as original, Image.open(base/"image.png") as tile:
            box=bounds(original,layout)[layout.index(spec["view"])]
            reference,at=extract(original,box)
            if box!=r["crop"] or list(at)!=origin["position"] or not np.array_equal(np.asarray(tile),np.asarray(reference)):
                raise ValueError("Altered source pixels in panel")
        return r
    if spec.get("originType")=="portrait" and r["inputs"]!={"portrait.png":h3.PORTRAIT}:
        raise ValueError("Expected the original portrait as the only visual input")
    if name.startswith("capture48_"):
        from h3_turn import verify_camera
        verify_camera(name,r)
    if name.startswith("shot_"):
        from h3_orbit import attempt,check_receipt
        check_receipt(attempt(bank.read(h3.HERE/"orla-orbit.json"),name),r)
    nodes = bank.read(base / "graph.json")
    if spec.get("lora") or any("lora" in v["class_type"].lower() for v in nodes.values()):
        raise ValueError("This study compares the base model only")
    def one(kind):
        node,=[v["inputs"] for v in nodes.values() if v["class_type"]==kind]
        return node
    files={Path(p).parent.name:Path(p).name for p in h3.LOCK["files"]}
    if (one("UNETLoader")["unet_name"]!=files["diffusion_models"]
            or one("CLIPLoader")["clip_name"]!=files["text_encoders"]
            or one("VAELoader")["vae_name"]!=files["vae"]
            or one("RandomNoise")["noise_seed"]!=r["seed"]):
        raise ValueError("Weights or noise seed changed")
    sched=one("BasicScheduler")
    if [sched["scheduler"],sched["steps"],sched["denoise"]]!=["simple",6,1.0]:
        raise ValueError("Unexpected sampling schedule")
    sampler=nodes[one("SamplerCustomAdvanced")["sampler"][0]]
    expected={"lcm":("SamplerLCM",dict(s_noise=1.1,s_noise_end=.9,noise_clip_std=0.)),
              "texture":("H3RealismSampler",dict(mode="spectral + texture 8 (richest detail)",eta=.85,
                          spectral_cutoff=.25,hf_scale=1.,detail=.07,texture_from=.55)),
              "spectral":("H3RealismSampler",dict(mode="spectral 6 (fast, highest likeness)",eta=.85,
                           spectral_cutoff=.25,hf_scale=1.,detail=.07,texture_from=.55)),
              "euler":("KSamplerSelect",dict(sampler_name="euler"))}
    kind,settings=expected[spec["sampler"]]
    from h3_quality import verify_path
    verify_path(nodes,kind)
    if sampler["class_type"]!=kind or any(sampler["inputs"].get(k)!=v for k,v in settings.items()):
        raise ValueError("Sampler mismatch")
    cond, = [v["inputs"] for v in nodes.values() if v["class_type"] == "MiniMaxH3ImageConditioning"]
    guides = [nodes[cond[f"images.image_{i}"][0]]["inputs"]["image"] for i in range(1, len(spec["guides"])+1)]
    if (guides != spec["guides"] or set(r["inputs"]) != set(guides) or
            cond["prompt"] != spec["prompt"] or [cond["width"], cond["height"]] != r["size"] or
            r["size"] != spec["size"] or "vae" not in cond):
        raise ValueError("Check guide order, text and camera")
    for g, sha in r["inputs"].items():
        if g in ("body.png", "portrait.png"):
            path=ROOT.parent/"h3"/g
        elif name.startswith("shot_") and "anchors" in spec:
            stem=Path(g).stem
            if (bank.read(INDEX)["files"][stem]["image.png"]!=sha or
                    spec["anchors"][guides.index(g)]!=sha or spec.get("source")!="direct" or
                    r["seed"]==bank.read(ROOT/stem/"receipt.json")["seed"]):
                raise ValueError("Changed bracket input or seed")
            path=ROOT/stem/"image.png"
        elif g in ("direct4_front.png","active16.png","active48.png","portrait48.png","scan48.png","even48.png","fade48.png","inset48.png","compact48.png","blend48.png") or (
                g=="capture48_rear4.png" and name.startswith("shot_") and
                name in bank.read(h3.HERE/"orla-orbit.json").get("fromRear",[])):
            anchor=Path(g).stem
            saved=bank.read(INDEX)["files"][anchor]
            if saved["image.png"]!=sha or spec.get("source")!="direct":
                raise ValueError("Changed capture anchor")
            if "anchor" in spec and (spec["anchor"]!=sha or (len(guides)!=1 and not name.startswith("shot_")) or
                    r["seed"]==bank.read(ROOT/anchor/"receipt.json")["seed"]):
                raise ValueError("Mismatched turn source or seed")
            path=ROOT/anchor/"image.png"
        elif g=="athlete.png":
            path=ROOT/"inputs"/g
            src=ROOT/"active48/image.png"
            if h3.digest(src)!=bank.read(INDEX)["files"]["active48"]["image.png"] or spec.get("source")!="direct":
                raise ValueError("Check cropped anchor")
            with Image.open(src) as original, Image.open(path) as stored:
                body=original.crop((352,0,5280,8448))
                body.thumbnail((1120,1920),Image.Resampling.LANCZOS)
                if not np.array_equal(np.asarray(body.convert("RGB")),np.asarray(stored)):
                    raise ValueError("Unexpected change inside the crop")
        elif g=="signed.png" and sha==h3.DESIGN:
            path=ROOT/"inputs"/g
        elif (g.endswith("_block.png") or spec.get("source")=="form" and g==guides[0]
              or name.startswith("shot_") and g==name+"_rays.png"):
            path=base/"guide.png"
            if pinned.get("guide.png")!=sha:
                raise ValueError("Missing or altered camera guide")
        elif g in ("shoulders_down.png","face_crop.png","cast16_guide.png","cast16_face.png","cast16_small.png","direct4_small.png"):
            path=ROOT/"inputs"/g
        else:
            raise ValueError("Unregistered input guide")
        if h3.digest(path)!=sha:
            raise ValueError(f"Restore the verified guide {path.name}")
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


def prepare_frame(cache, name, pin, book, *, current=False):
    base = ROOT / name
    r = checked(name, pin)
    spec = r["study"]
    view = spec["view"]
    with Image.open(base / "image.png") as im:
        if list(im.size) != r["size"] or im.format != "PNG":
            raise ValueError("Mismatched output")
        box = box_for(im) if view != "sheet" else [0, 0, *im.size]
        if name.startswith("capture48_") and (min(box[:2])<=0 or box[0]+box[2]>=im.width or box[1]+box[3]>=im.height):
            from h3_colour import interior_figure
            small=im.resize((682,1023),Image.Resampling.LANCZOS)
            yy,xx=np.nonzero(interior_figure(np.asarray(small.convert("RGB"))))
            box=np.rint(np.array([xx.min(),yy.min(),np.ptp(xx)+1,np.ptp(yy)+1])*
                        (np.array(im.size*2)/np.array(small.size*2))).astype(int).tolist()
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
                fields["models"] != r["extensions"] or fields["view"]!=view):
            raise ValueError("Check field registration")
        with np.load(base / "fields.npz", allow_pickle=False) as arrays:
            channels(cache, frame, working, arrays, fields,
                     base/"image.png" if spec.get("source") in {"direct","signed"} else None,current=current)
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
    if "origin" in r:
        frame["origin"]=dict(r["origin"],box=r["crop"])
    if "angle" in spec and spec.get("source") not in {"direct","signed"}:
        from camera_review import compare
        compare(frame, working)
    if "focusEyes" in frame and view == "front":
        from h3_metrics import exposure
        with Image.open(base / "image.png") as original:
            frame["light"] = exposure(original, frame["focusEyes"])
    return frame


def publish(book, only=None):
    cache = bank.Cache(bank.BANK, False)
    updates, frames, corrected, archived, early = {}, {}, {}, {}, {}
    for key, group in book["groups"].items():
        if only and key not in only:
            continue
        selected = {}
        current=group.get("valid",False)
        preview=group.get("colourOnly",False)
        collection=early if preview else corrected if current else frames
        for name in group["jobs"]:
            if name not in collection:
                pins=book["files"][name]
                if preview:
                    pins={k:v for k,v in pins.items() if not k.startswith("fields.")}
                collection[name] = prepare_frame(cache,name,pins,book,current=current)
            f = collection[name]
            if name in group.get("notes", {}):
                # A colour-only comparison may predate the first map for this
                # image. Preserve its dated review, even on a full replay.
                f = dict(f, note=group["notes"][name])
            angle = NAMES[f["study"]["view"]]
            if group.get("rearTest"):
                from h3_profile import BACK, ALL_BACK, posterior, upper_rear_edge
                from h3_quality import compare
                if group["jobs"] not in (list(BACK),list(ALL_BACK)) or angle!="Rear":
                    raise ValueError("Require the matched rear cameras")
                angle=ALL_BACK[name]
                base=next(iter(BACK))
                changes=compare(bank.read(ROOT/base/"graph.json"),bank.read(ROOT/name/"graph.json"))
                if changes!=([] if name==base else ["other"]):
                    raise ValueError("Check the matched prompt comparison")
                with Image.open(ROOT/name/"image.png") as original:
                    rgb=np.asarray(original.resize((1364,2046),Image.Resampling.LANCZOS))
                    f=dict(f,posterior=posterior(rgb))
                if f.get("maps"):
                    arc=upper_rear_edge(name)
                    if arc:
                        f["edge"]=[*f["edge"],arc]
            if angle in selected:
                raise ValueError("Duplicate view")
            selected[angle] = f
        if group.get("calibrate"):
            from h3_metrics import evaluate
            selected = evaluate(selected,profile=group.get("poseAnchor","Left"),
                                pose_parameters="poseAnchor" in group)
        if group.get("bilateral"):
            from h3_angles import assess
            for f in selected.values():
                f["bilateral"] = assess(f,selected["Front"])
        if group.get("arcs"):
            from h3_profile import upper_arc
            for f in selected.values():
                arc=upper_arc(f["job"],cache,f)
                if arc:
                    f["edge"]=[*f["edge"],arc]
        if group.get("rangeAxes"):
            from h3_angles import range_axes
            for f in selected.values():
                with np.load(ROOT/f["job"]/"fields.npz",allow_pickle=False) as data:
                    f["rangeAxes"]=range_axes(data["pointmap"],data["pose"])
        if group.get("outline"):
            from h3_outline import diagnose
            diagnose(selected,book,cache,legacy=group["outline"])
        if group.get("profiles"):
            from h3_profile import dimensions
            for label,f in list(selected.items()):
                view=f["study"]["view"]
                if view not in ("left","right","rear") or f.get("bilateral",{}).get("status")=="Wrong direction":
                    continue
                if f.get("turnCheck",{}).get("status") in {"Head only","Body only"}:
                    continue
                with Image.open(ROOT/f["job"]/"image.png") as original:
                    rgb=np.asarray(original.resize((1364,2046),Image.Resampling.LANCZOS))
                    selected[label]=dict(f,profile=dimensions(rgb,view))
        role = "h3-" + key
        seeds = sorted({h3.job_seed(f["study"]) for f in selected.values()})
        data = dict(name="orla", role=role, kind="body", h3Study=group["title"], frames=selected,
                    inputs={"seed":seeds[0] if len(seeds)==1 else " / ".join(map(str,seeds)),
                            "design":h3.DESIGN}, stats={}, views=list(selected),
                    finding=group.get("finding", "Unapproved reference study"))
        if key in {"primary","active16","active48"}:
            import copy
            # Keep previous marked links reproducible as new channels are added.
            legacy=copy.deepcopy(data)
            for f in legacy["frames"].values():
                for d in ("images","placement"):
                    f.get(d,{}).pop("excluded",None)
            cache.blob(bank.encode(legacy),"json")
        if key=="primary":
            for f in legacy["frames"].values():
                for d in ("images","placement"):
                    for ch in ("spot","controlZ"):
                        f.get(d,{}).pop(ch,None)
            old=cache.blob(bank.encode(legacy), "json").split(".")[0]
            if old!="5a877071f3d4e45f8d9f51ae1e7a08d8f4e44553a9aad8a611144976f5967895":
                raise ValueError("Original torso report changed")
        elif not current and group["jobs"]==[key] and "fields.json" in book["files"][key]:
            # Links previously shared before the maps were available.
            legacy=data.copy()
            before={k:v for k,v in book["files"][key].items() if not k.startswith("fields.")}
            legacy["frames"]={angle:prepare_frame(cache,key,before,book)}
            cache.blob(bank.encode(legacy),"json")
        ident = cache.blob(bank.encode(data), "json").split(".")[0]
        # Preserve links to the original untrimmed range. Projects pinned to
        # these receipts keep replaying. New downloads default to valid rays.
        if not current and any(f.get("maps") and f["study"].get("source")=="direct" for f in selected.values()):
            revised={}
            for label,f in selected.items():
                job=f["job"]
                if job not in corrected:
                    corrected[job]=prepare_frame(cache,job,book["files"][job],book,current=True)
                revised[label]=corrected[job]
            if group.get("calibrate"):
                revised=evaluate(revised)
            if key in {"even48","fade48","inset48","compact48","blend48"}:
                # The first soft-edge display omitted very bright transitions.
                prior={angle:prepare_frame(cache,key,book["files"][key],book,current="dark")}
                cache.blob(bank.encode(dict(data,frames=prior)), "json")
            # Saved links to the first positive-depth mask predate support
            # for violet transitions. Retain the report, never rewrite it.
            if key in {"active48","active16","primary","mixed","scan48","portrait48","even48","fade48","inset48","sweep"}:
                old={}
                for label,f in selected.items():
                    job=f["job"]
                    if job not in archived:
                        archived[job]=prepare_frame(cache,job,book["files"][job],book,current="archive")
                    old[label]=archived[job]
                if group.get("calibrate"):
                    old=evaluate(old)
                cache.blob(bank.encode(dict(data,frames=old)), "json")
            ident=cache.blob(bank.encode(dict(data,frames=revised)), "json").split(".")[0]
        updates[role] = dict(title="H3 · " + group["title"], key=ident, views=data["views"], kind="body")
        print(key, ident)
    with bank.updating(bank.REVIEW / "catalog.json") as catalog:
        # A historical gallery replay can leave a newer shape review in place
        # only when the exact underlying photographs still match.
        original="h3-orbitSelected"
        prior=catalog["orla"].get(original,{})
        if original in updates and prior.get("key")==updates[original]["key"] and prior.get("results"):
            updates[original]["results"]=prior["results"]
            for extension in ("ground","locks"):
                if prior.get(extension):
                    updates[original][extension]=prior[extension]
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
        capture=checked(name, files)
        book["files"][name] = files
        if not capture.get("origin") and not name.startswith(("capture48_", "shot_")):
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
