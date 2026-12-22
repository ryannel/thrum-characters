"""Private native-resolution notebook comparisons, persistent choices and offline handoff."""
from pathlib import Path
import sys
from urllib.parse import urlencode

import cv2
import numpy as np
from PIL import Image

import h3_drive_plan as d

sys.path.insert(0, str(d.ROOT / "pipeline"))
from h3_publish import bank, URL, box_for
from h3_metrics import channels, unit, subject_range, paint, boundary
from h3_colour import pigment
from h3_cover_review import chords
from h3_field_return import verify_return
from h3_realism_portrait import SIGNED

BANK = bank.BANK / "review"
EXAMPLES = {"feather48": "Revised · control only", "flush48": "Dedicated head · hair copied",
            "panel48": "Front panel · eyes missing"}
CHECKS = ("identity", "pose", "lighting", "covers", "geometry")
VIEWS = dict(zip(d.CAMERAS, ("Front", "L 45", "Left", "L 135", "Rear", "R 135", "Right", "R 45",
                           "High", "Low", "Low L", "Low R"), strict=True))


def cover_edges(n, z, blue, body):
    """Keep the original three-component screen for historical controls.

    A continuous fitted top is one blue component. Sample it as a whole,
    plus the upper and remaining edges of the second component (briefs).
    """
    _, labels, stats, centres = cv2.connectedComponentsWithStats(blue.astype("uint8"))
    pieces = [i for i in range(1, len(stats)) if stats[i, 4] >= 100]
    if len(pieces) != 2:
        return chords(n, z, blue, body)
    top, bottom = sorted(pieces, key=lambda i: centres[i, 1])
    if stats[top, 1] + stats[top, 3] >= stats[bottom, 1]:
        raise ValueError("Check separation of the fitted upper and lower covers")
    briefs = labels == bottom
    waist = (np.arange(len(labels))[:, None] == np.argmax(briefs, axis=0)) & briefs
    regions = dict(Upper=labels == top, Waist=waist, Lower=briefs & ~waist)
    checks = {}
    for label, region in regions.items():
        value = boundary(n, z, blue, body, label, region)
        if not value:
            raise ValueError("Inspect the missing boundary measurements for " + label)
        checks[label] = dict(count=value["count"], turn=dict(edge=value["turn"], nearby=value["near"]),
                             depth=dict(ratio=value["ratio"]))
    return checks


def example(name):
    if name not in EXAMPLES:
        raise ValueError("Unknown example")
    root = d.HOME.parent / "realism"
    path = root / name
    row = d.read(path / "receipt.json")
    proof = d.read(d.h3.HERE / (name[:-2] + "-evidence.json"))
    fields = path / "observations"
    if (row["variant"] != name or row["sha256"] != proof["photo"]
            or d.h3.digest(path / "image.png") != proof["photo"] or row["graph"] != d.h3.digest(path / "graph.json")
            or verify_return(row, fields) != d.read(d.h3.HERE / "cover-evidence.json")[name[:-2]]["maps"]):
        raise ValueError("Restore the private front example")
    from h3_source_fields import TAKES
    return path, {p.name: p for p in TAKES[name[:-2]].inputs()}, fields


def windows(cache, path, frame):
    offset = (path / "samples.json").is_file()
    source = "samples" if offset else "tiles"
    record = d.read(path / (source + ".json"))
    frame["tiles"] = record["sha256"]
    if offset:
        from h3_capture_samples import SLOTS
        regions = {k:dict(box=record["plan"]["jobs"]["normal"+k]["box"], size=[768,1024]) for k in SLOTS}
    else:
        regions = record["regions"]
    with np.load(path / (source + ".npz"), allow_pickle=False) as arrays, Image.open(path / "image.png") as original:
        for suffix, region in regions.items():
            x, y, r, b = region["box"]
            rgb = np.asarray(original.crop((x,y,r,b)).resize(tuple(region["size"]), Image.Resampling.LANCZOS))
            z = arrays["pointmap" + suffix][:,:,2]
            n = unit(arrays["normal" + suffix])
            try:
                body = subject_range(rgb, z, n)
            except ValueError:
                frame.setdefault("missed", []).append(suffix)
                continue
            grey, normal, _ = paint(cache, n, z, body)
            for kind, file in (("Depth", grey), ("Normal", normal)):
                channel = suffix[1:] + kind
                frame["images"][channel] = file
                frame["placement"][channel] = [x, y, r - x, b - y]


def assemble(cache, name, *, extra_links=None):
    if name in EXAMPLES:
        path, inputs, fields = example(name)
    else:
        path = d.folder(name)
        fields = path if (path / "fields.json").exists() else None
        d.verified(name, maps=bool(fields))
        inputs = {k: path / "inputs" / k for k in d.signed_plan(name)["study"]["guides"]}
    rec = d.read(path / "receipt.json")
    spec = rec["study"]
    image = path / "image.png"
    with Image.open(image) as photo:
        box = box_for(photo)
        working = photo.resize((1364, 2046), Image.Resampling.LANCZOS)
        thumb = working.copy()
        thumb.thumbnail((150, 150))
    for guide in spec["guides"]:
        if Path(guide).name != guide:
            raise ValueError("Expected direct picture inputs")
        key = cache.blob(inputs[guide].read_bytes(), "png")
        if key != rec["inputs"][guide] + ".png":
            raise ValueError("Changed input " + guide)
    frame = dict(job=name, images=dict(colour=cache.blob(image.read_bytes(), "png"),
                                      guide=rec["inputs"]["pose.png"] + ".png"),
                 thumb=bank.image(cache, np.asarray(thumb)), size=rec["size"], crop=[0,0,*rec["size"]], box=box,
                 study=spec, seconds=rec["seconds"], source=rec["sha256"], graph=rec["graph"],
                 guides=rec["inputs"], note=EXAMPLES.get(name, "Notebook capture · inspect before use"))
    if fields:
        meta = d.read(fields / "fields.json")
        with np.load(fields / "fields.npz", allow_pickle=False) as arrays:
            channels(cache, frame, working, arrays, meta, image, current=True)
            if spec["view"] == "front":
                try:
                    checks = {}
                    with Image.open(image) as original:
                        for suffix in ("", "_crop"):
                            region = meta["regions"][suffix or "full"]
                            rgb = np.asarray(original.crop(region["box"]).resize(tuple(region["size"]), Image.Resampling.LANCZOS))
                            z = arrays["pointmap" + suffix][:,:,2]
                            n = unit(arrays["normal" + suffix])
                            checks[suffix or "full"] = cover_edges(n, z, pigment(rgb), subject_range(rgb, z, n))
                    frame["coverChecks"] = checks
                except ValueError as err:
                    frame["warning"] = str(err)
        frame["maps"] = meta["sha256"]
        if (path / "tiles.json").exists() or (path / "samples.json").exists():
            windows(cache, path, frame)
        if (path / "samples.json").exists():
            import h3_drive_front
            try:
                frame["offsets"], difference = h3_drive_front.inspect_offsets(cache, path, frame)
                if extra_links is not None:
                    extra_links["Depth difference"] = difference
            except ValueError as err:
                frame["warning"] = "Could not register the four depth readings. " + str(err)
    return frame


def href(key, view, *, signed=False, **state):
    left = view if not signed or view in ("Front", "L 45", "Left", "Rear") else "Front"
    return URL + "&" + urlencode(dict(a=SIGNED if signed else key, b=key, u=left,
                                      v=view, **state))


def publish(names):
    cache = bank.Cache(bank.BANK, False)
    frames, extra_links = {}, {}
    for job in names:
        f = assemble(cache, job, extra_links=extra_links)
        label = VIEWS[f["study"]["view"]]
        if label in frames:
            raise ValueError("Choose one take per view")
        frames[label] = f
    first = next(iter(frames))
    seeds = sorted({f["study"]["seed"] for f in frames.values()})
    title = EXAMPLES.get(names[0], "Working turn" if len(frames) > 1 else "Take " + names[0][-6:])
    report = dict(name="orla", role="h3-drive", kind="body", h3Study=title, drive=dict(signed=SIGNED),
                  views=list(frames), frames=frames, inputs=dict(seed=" / ".join(map(str, seeds)), design=d.h3.DESIGN),
                  stats={}, finding="Requested angles are guides. Verify the returned pose and map boundaries.")
    key = Path(cache.blob(bank.encode(report), "json")).stem
    f = frames[first]
    mapped = "maps" in f
    links = {"Design": href(key, first, signed=True, region="Fit"),
             "Face": href(key, first, signed=True, region="Face"),
             "Pose + prompt": href(key, first, region="Fit", l="guide", prompts=1)}
    if mapped:
        links.update({"Depth + normals": href(key, first, region="Fit", l="depth", r="normal"),
                      "Upper edge": href(key, first, region="Torso", r="nearNormal"),
                      "Waist": href(key, first, region="Waist", l="nearDepth", r="nearNormal")})
    if "offsets" in f:
        import h3_drive_front
        links.update(h3_drive_front.links(f["offsets"]))
        links.update(extra_links)
    if first == "Front" and mapped and len(names) == 1 and names[0] not in EXAMPLES:
        import h3_drive_front
        links.update(h3_drive_front.saved_hollow(names[0], key))
    if names == ["feather48"]:
        # Navigate to the reviewed example only when installed on this machine.
        import h3_drive_front
        import h3_drive_residual
        control = d.read(d.h3.HERE / "studio-offsets.json")
        offsets = control["measurements"]
        def installed(row):
            keys = [row["index"], *row["keys"].values()]
            return all((BANK / (k + ".json")).is_file() and d.h3.digest(BANK / (k + ".json")) == k for k in keys)
        if f["source"] == control["source"] and installed(offsets):
            links.update(h3_drive_front.links(offsets))
            registration = d.read(d.h3.HERE / "studio-registration.json")
            if (registration["source"] == f["source"] and registration["originalIndex"] == offsets["index"]
                    and installed(registration)):
                links["Depth difference"] = h3_drive_residual.link(registration)
        relief = d.read(d.h3.HERE / "feather-relief.json")
        study = relief["review"]
        report = BANK / (study["report"] + ".json")
        if (f["source"] == relief["image"] and report.is_file() and d.h3.digest(report) == study["report"]):
            proof = d.read(d.h3.HERE / "feather-edges.json")
            latest = proof["review"]
            measured = BANK / (latest["report"] + ".json")
            if (proof["parent"] == study["report"] and proof["edges"]["source"] == f["source"]
                    and measured.is_file() and d.h3.digest(measured) == latest["report"]):
                import h3_edge_checks
                study = latest
                links.update(h3_edge_checks.link(study, proof["edges"]))
            links["Compare hollows"] = "http://127.0.0.1:5204/sculpt/?" + urlencode(dict(
                walk=study["report"],run=study["run"],before=1,versus="joint",region="head",x=.001776,y=-.394886,z=6.5))
    for k, label, region in (("head", "Head", "Face"), ("hand", "Hand", "Hand"), ("other", "Other hand", "Other hand"),
                             ("footA", "Foot A", "Feet"), ("footB", "Foot B", "Feet")):
        if k + "Normal" in f["images"]:
            links[label] = href(key, first, region=region, l="normal", r=k+"Normal", follow=1)
    result = dict(job=names[0], key=key, links=links, sha=f["source"], size=f["size"], mapped=mapped,
                  missed=f.get("missed", []), images=f["images"], edges=f.get("coverChecks", {}).get("_crop"),
                  general=f.get("edge"), warning=f.get("warning"), prompt=f["study"]["prompt"],
                  example=names[0] in EXAMPLES, offsets=f.get("offsets"), view=f["study"]["view"])
    if first == "Front":
        from h3_edge_light import inspect
        inspect(result, BANK / f["images"]["colour"], f, d.grids(f["size"])["_crop"], href)
    return result


def select(job, key, checks, note):
    if job in EXAMPLES or sorted(checks) != sorted(CHECKS) or not isinstance(note, str) or not note.strip():
        raise ValueError("Review all five checks and record a reason for keeping this new take")
    if len(note) > 1500:
        raise ValueError("Shorten the review note")
    plan = d.verified(job, maps=True)
    view = plan["study"]["view"]
    reviewed = publish([job])
    if reviewed["key"] != key or reviewed["warning"]:
        raise ValueError("Resolve the cover warning or inspect the current maps before selecting")
    choices = d.selections()
    if view != "front" and choices.get("front", {}).get("job") != plan["anchor"]:
        raise ValueError("This job uses a different front")
    row = dict(job=job, review=key, pins=d.pins(job), note=note.strip(), checks=list(CHECKS))
    if view == "front" and choices.get("front", {}).get("job") != job:
        choices = {}   # Old selections survive as immutable manifests.
    choices[view] = row
    encoded = d.encode(choices)
    d.put(d.HOME / "history" / (d.sha(encoded) + ".json"), encoded)
    d.put(d.HOME / "selected.json", encoded, replace=True)
    return dict(message="Kept " + d.LABEL[view] + " for this reference set. The sculpt is still unlocked.")


def export():
    """Replay the active set from private bytes and register immutable, offline sculpt inputs."""
    choices = d.selections()
    if not choices or "front" not in choices:
        raise ValueError("Select the first front and its maps first")
    records, pins = [], {}
    for view in d.CAMERAS:
        if view not in choices:
            continue
        row = choices[view]
        job = row["job"]
        plan = d.verified(job, maps=True)
        if (row["pins"] != d.pins(job) or plan["study"]["view"] != view
                or (view != "front" and plan["anchor"] != choices["front"]["job"])
                or row["checks"] != list(CHECKS)):
            raise ValueError("Stale selection " + view)
        records.append(dict(row, view=view, angle=list(d.CAMERAS[view]), auxiliary=view not in d.VIEWS,
                            size=plan["study"]["size"]))
        pins[job] = row["pins"]
    report = publish([r["job"] for r in records])
    data = dict(schema=1, subject="orla", design=d.h3.DESIGN, front=choices["front"]["job"], approved=False,
                missing=[v for v in d.VIEWS if v not in choices], frames=records, files=pins, review=report["key"])
    payload = d.encode(data)
    path = d.put(d.HOME / "sets" / (d.sha(payload) + ".json"), payload)
    links = replay(path)
    return dict(path=str(path), links=links, missing=data["missing"],
                message=f"Verified {len(records)} private captures. {len(data['missing'])} core views remain.")


def replay(path):
    if path.parent != d.HOME / "sets" or path.stem != d.h3.digest(path):
        raise ValueError("Choose the exact saved set")
    import h3_body
    data = d.read(path)
    if (data.get("schema") != 1 or data.get("subject") != "orla" or data.get("design") != d.h3.DESIGN
            or data.get("approved") is not False):
        raise ValueError("Expected a private Orla selection with the signed design unchanged")
    frames = data["frames"]
    views = [row["view"] for row in frames]
    if (not frames or views[0] != "front" or data["front"] != frames[0]["job"]
            or views != [view for view in d.CAMERAS if view in views]
            or data["missing"] != [view for view in d.VIEWS if view not in views]
            or data["files"] != {row["job"]: row["pins"] for row in frames}):
        raise ValueError("Inconsistent camera list, front or saved originals")
    before = h3_body.RAW
    try:
        h3_body.RAW = d.HOME / "takes"
        for row in data["frames"]:
            name = row["job"]
            plan = d.verified(name, maps=True)
            view = row["view"]
            if (d.pins(name) != data["files"][name] or view != plan["study"]["view"]
                    or (view != "front" and plan["anchor"] != data["front"])
                    or row["size"] != plan["study"]["size"] or row["angle"] != list(d.CAMERAS[view])
                    or row["auxiliary"] is not (view not in d.VIEWS)
                    or row["checks"] != list(CHECKS) or not row["note"].strip()):
                raise ValueError("Changed capture")
            if not row["auxiliary"]:
                h3_body.describe(name, data["files"])
        report = publish([r["job"] for r in data["frames"]])
        if report["key"] != data["review"]:
            raise ValueError("The rebuilt comparison changed")
        if len(frames) > 1:
            import h3_drive_front
            report["links"].update(h3_drive_front.saved_hollow(data["front"], frames[0]["review"]))
        return report["links"]
    finally:
        h3_body.RAW = before
