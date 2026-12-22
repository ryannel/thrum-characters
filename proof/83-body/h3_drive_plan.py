"""Private, offline Orla shot plans. The controller and the GPU see the same graph."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import h3
from h3_block import VIEWS
from h3_brief import LEVEL, TILT
from h3_realism import native_png, graph_hash, locks
from PIL import Image, ImageOps

ROOT = h3.HERE.parents[1]
HOME = ROOT / ".cache/body83/drive"
if os.getenv("THRUM_OFFLINE") == "1" and re.fullmatch("drive-check-[a-z0-9_]{8}", os.getenv("THRUM_NOTEBOOK_FIXTURE", "")):
    HOME = HOME.parent / os.environ["THRUM_NOTEBOOK_FIXTURE"]
SCHEMA = 3
SIZES = {"draft": (1664, 2496), "reference": (3328, 4992), "detail": h3.SIZE}
LOCAL_LIMIT = 24 * 1024 * 1024
KEY = re.compile(r"[a-f0-9]{64}")
CAMERAS = {**VIEWS, "lowLeft": (45, -55), "lowRight": (-45, -55)}
LABELS = ("Front", "Left 45°", "Left profile", "Left 135°", "Rear", "Right 135°",
          "Right profile", "Right 45°", "High left", "Low rear", "Low front left", "Low front right")
LABEL = dict(zip(CAMERAS, LABELS, strict=True))
ANGLES = {**LEVEL, **TILT, **{k: f"Front three-quarter view facing image {side}, looking up "
          "from 55 degrees below. The underside of the chin, hands and soles are visible."
          for k, side in (("lowLeft", "left"), ("lowRight", "right"))}}
SOURCES = {"sheet": "Signed sheet + native face crop", "simple": "Signed sheet only",
           "panel": "Signed front + native face crop",
           "local": "Signed sheet + local Orla face"}
LOOK = "Keep her exact likeness, expression, natural complexion, freckles and body proportions."
LIGHT = ("Flat, soft neutral light from all sides. Fine irregular skin texture and subtle colour "
         "variation, matte and free of glare. Featureless near-white background. Full-frame camera, "
         "85 mm at f/8, sharp from head to toe.")
COVERS = ("She wears a fitted, fully opaque matte blue swim top with complete chest coverage "
          "and matching fully opaque fitted swim briefs with full front and rear coverage. "
          "The seamless fabric sits flush with soft edges and no compression.")
REAR = ("She wears the same fully opaque fitted blue swim top and matching opaque blue swim briefs "
        "with full rear coverage. The seamless fabric sits flush with soft edges and no compression.")
WORKER = ("h3.py", "h3_setup.py", "h3-models.json", "h3-turn-models.json",
          "h3_fields.py", "h3_colour.py", "h3_sensors.py", "h3_drive_worker.py")
JOB = re.compile(r"drive_[a-z0-9]+_[a-f0-9]{16}")
RENDER = ("graph.json", "image.png", "receipt.json")
MAPS = ("fields.npz", "fields.json")
TILES = ("tiles.npz", "tiles.json")
SAMPLES = ("samples.npz", "samples.json")


def offset_worker():
    # Staged only for a separately confirmed measurement. Keep the colour
    # graph and all previously prepared takes byte-for-byte unchanged.
    from h3_capture_samples import WORKER as sensors
    return {f: h3.digest(h3.HERE / f) for f in (*sensors, "h3_drive_offsets.py") if f not in WORKER}


def read(path):
    return json.loads(path.read_bytes())


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def put(path, data, *, replace=False):
    """Atomic installs even on a failed fetch. A pinned result is never overwritten."""
    if path.is_symlink() or not path.resolve().is_relative_to(HOME.resolve()):
        raise ValueError("Keep the private drive under its own cache")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as t:
        t.write(data)
    temp = Path(t.name)
    try:
        if replace:
            temp.replace(path)
        else:
            try:
                path.hardlink_to(temp)
            except FileExistsError:
                if h3.digest(path) != sha(data):
                    raise ValueError("Changed cached file " + path.name)
    finally:
        temp.unlink(missing_ok=True)
    return path


def folder(name):
    if not isinstance(name, str) or not JOB.fullmatch(name):
        raise ValueError("Choose a saved notebook take")
    path = HOME / "takes" / name
    if path.is_symlink() or not path.resolve().is_relative_to(HOME.resolve()):
        raise ValueError("Invalid take path")
    return path


def add_reference(role, content, orla):
    """Accept only a file the user selected. Never follow a supplied path or keep metadata."""
    if role not in ("face", "pose") or orla is not True:
        raise ValueError("Confirm this is a covered adult Orla reference or her pose drawing")
    return save_picture(role, content)


def save_picture(role, content):
    if role not in ("picture", "face", "pose"):
        raise ValueError("Check picture role")
    if not isinstance(content, str) or not 0 < len(content) <= 4 * LOCAL_LIMIT // 3:
        raise ValueError("Choose one PNG or JPEG up to 24 MiB")
    raw = base64.b64decode(content, validate=True)
    with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG")) as img:
        if (min(img.size) < 32 or max(img.size) > 10000 or img.width * img.height > 50_000_000
                or getattr(img, "is_animated", False)):
            raise ValueError("Choose a single still between 32 px and 50 MP")
        # Composite alpha onto white so the model and the thumbnail see the same pixels.
        layer = ImageOps.exif_transpose(img).convert("RGBA")
        clean = Image.new("RGB", layer.size, "white")
        clean.paste(layer, mask=layer.getchannel("A"))
        data = native_png(clean)
    digest = sha(data)
    put(HOME / "references" / role / (digest + ".png"), data)
    return digest


def reference(role, digest):
    if role not in ("face", "pose", "picture") or not isinstance(digest, str) or not KEY.fullmatch(digest):
        raise ValueError("Choose a saved local Orla " + role + " reference")
    path = HOME / "references" / role / (digest + ".png")
    if (path.is_symlink() or path.parent.is_symlink() or not path.resolve().is_relative_to(HOME.resolve())
            or h3.digest(path) != digest):
        raise ValueError("The chosen reference changed. Add and preview it again.")
    return path


def assets(source, face_ref=""):
    from h3_focus import crop, PNG
    from h3_panel import PNG_PANEL
    sys.path.insert(0, str(h3.HERE.parent / "82-references"))
    try:
        from designs import approved
        record, raw = approved("orla")
    finally:
        sys.path.pop(0)
    if source not in SOURCES or record["sha256"] != h3.DESIGN or sha(raw) != h3.DESIGN:
        raise ValueError("Restore the signed Orla sheet")
    data = HOME / "inputs"
    sheet = put(data / "signed.png", raw)
    body = sheet
    detail = None
    if source == "panel":
        with Image.open(sheet) as im:
            body = put(data / "panel.png", native_png(im.crop(h3.CROP)))
        if h3.digest(body) != PNG_PANEL:
            raise ValueError("Incorrect body crop")
    if source == "local":
        detail = reference("face", face_ref)
    elif source != "simple":
        detail = put(data / "detail.png", crop(sheet))
        if h3.digest(detail) != PNG:
            raise ValueError("Incorrect face crop")
    return body, detail


def pose(view, pose_ref=""):
    from h3_pose_lines import diagram
    from h3_framed import SKELETON
    if view not in CAMERAS:
        raise ValueError("Choose a camera")
    if pose_ref:
        return reference("pose", pose_ref)
    path = HOME / "guides" / (view + ".png")
    if view != "front" or not path.exists():
        # Also compare any existing cached diagram with the prescribed camera.
        put(path, native_png(diagram(CAMERAS[view])))
    if path.is_symlink() or (view == "front" and h3.digest(path) != SKELETON):
        raise ValueError("Check the joint drawing")
    return path


def wording(view, source, likeness, light, direction=""):
    for text in (likeness, light, direction):
        if (not isinstance(text, str) or len(text) > 1200 or "<" in text or ">" in text
                or not text.replace("\n", " ").isprintable() and text):
            raise ValueError("Use plain text up to 1,200 characters per field. Picture numbers are generated.")
        if re.search(r"\b(?:nud(?:e|ity)|naked|undress\w*|topless|bottomless|unclothed|transparent|"
                     r"translucent|see[\s-]*through|sheer|body[\s-]*paint\w*|paint\w*|pigment\w*|"
                     r"no (?:clothing|clothes|covers)|remove (?:her |the )?(?:top|covers|briefs|clothes)|"
                     r"child\w*|teen\w*|minor|underage)\b", text, re.I):
            raise ValueError("Keep the adult subject in fully opaque fitted blue swimwear")
    if not likeness.strip() or not light.strip():
        raise ValueError("Enter both appearance and lighting")
    high = view in ("front", "left45", "right45", "high", "lowLeft", "lowRight")
    rear = view in ("rear", "left135", "right135", "low")
    opening = ("The adult woman shown in the four views of <Picture 1> is <Subject 1>."
               if view == "front" and source in ("simple", "sheet", "local")
               else "The adult woman in <Picture 1> is <Subject 1>.")
    face = ("<Picture 3> is a close-up of her face." if view == "front" and source != "simple" else "")
    if view != "front":
        opening += " Keep her appearance, scale and covers identical."
    eyes = ("Both eyes are open with visible irises, pupils, whites and natural lid folds." if high else
            "" if rear else "The visible eye is open with a clear iris and pupil.")
    return " ".join(s for s in (
        opening, face, "The pose and camera in <Picture 2> are <Subject 2>.",
        "The target image is a single unretouched full-length professional colour photograph of <Subject 1>.",
        "Use <Subject 2> only for the pose, viewpoint and framing.",
        ANGLES[view], direction.strip(), "Keep the feet apart and the fingers spread.",
        "Keep her exact build, natural complexion and hairless scalp." if rear else likeness.strip(),
        "" if rear else "Hairless scalp, bare brows and lash-free lids.",
        eyes, REAR if rear else COVERS, light.strip()) if s)


def graph_for(name, spec):
    # Rebuild the recorded base graph without importing ComfyScript on the Mac.
    # The worker must compare its *actual* ComfyScript graph before queueing.
    graph = read(h3.HERE / "drive-graph.json")
    cond = graph["MiniMaxH3ImageConditioning.0"]["inputs"]
    for i, guide in enumerate(spec["guides"]):
        slot = "LoadImage." + str(i)
        graph[slot] = dict(class_type="LoadImage", inputs=dict(image=guide))
        cond[f"images.image_{i+1}"] = [slot, 0]
    cond.update(prompt=spec["prompt"], width=spec["size"][0], height=spec["size"][1])
    graph["SaveImage.0"]["inputs"]["filename_prefix"] = name
    graph["RandomNoise.0"]["inputs"]["noise_seed"] = spec["seed"] if spec.get("view") == "image" else h3.job_seed(spec)
    return graph


def options(view="front", source="sheet", seed=h3.SEED, likeness=LOOK, light=LIGHT, direction="",
            face_ref="", pose_ref="", resolution="draft"):
    if view not in CAMERAS or source not in SOURCES or type(seed) is not int or resolution not in SIZES:
        raise ValueError("Check the selected view, source, resolution and seed")
    h3.job_seed(dict(seed=seed))
    if (source == "local") != bool(face_ref) and view == "front":
        raise ValueError("Select a local Orla face for the third picture")
    if any(ref != "" and (not isinstance(ref, str) or not KEY.fullmatch(ref)) for ref in (face_ref, pose_ref)):
        raise ValueError("Choose an existing Orla reference")
    return dict(view=view, source=source, seed=seed, likeness=likeness, light=light,
                direction=direction, face_ref=face_ref, pose_ref=pose_ref, resolution=resolution)


def selections():
    path = HOME / "selected.json"
    return read(path) if path.is_file() else {}


def prepare(**params):
    if params.get("source") == "image":
        import h3_drive_images
        return h3_drive_images.plan(**params)
    locks()
    args = options(**params)
    view = args["view"]
    guide = pose(view, args["pose_ref"])
    anchor = None
    if view == "front":
        body, detail = assets(args["source"], args["face_ref"])
    else:
        selected = selections().get("front")
        if not selected:
            raise ValueError("Inspect and select one covered front before building the other views")
        anchor = selected["job"]
        initial = verified(anchor, maps=True)
        if selected["pins"] != pins(anchor) or initial["study"]["view"] != "front":
            raise ValueError("Restore the selected front and maps")
        body, detail = folder(anchor) / "image.png", None
        args.update({k: initial["options"][k] for k in ("source", "likeness", "light", "face_ref")})
    paths = [body, guide] + ([detail] if detail else [])
    detail_name = "local.png" if args["source"] == "local" else detail.name if detail else ""
    spec = dict(prompt=wording(view, args["source"], args["likeness"], args["light"], args["direction"]),
                guides=[body.name if not anchor else "front.png", "pose.png"] + ([detail_name] if detail else []),
                size=list(SIZES[args["resolution"]]), sampler="lcm", seed=args["seed"], source="direct" if anchor else "signed",
                view=view, angle=list(CAMERAS[view]), anchor=h3.digest(body), pose=h3.digest(guide))
    files = {f: h3.digest(h3.HERE / f) for f in WORKER}
    guides = dict(zip(spec["guides"], map(h3.digest, paths), strict=True))
    key = graph_hash(dict(schema=SCHEMA, anchor=anchor, spec=spec, inputs=guides, worker=files))
    name = "drive_" + view.lower() + "_" + key[:16]
    graph = graph_for(name, spec)
    plan = dict(schema=SCHEMA, job=name, anchor=anchor, options=args, calls=1, retries=0, study=spec, inputs=guides,
                graph=graph_hash(graph), files=files)
    path = folder(name)
    for filename, src in zip(spec["guides"], paths, strict=True):
        put(path / "inputs" / filename, src.read_bytes())
    if not (path / "plan.json").exists():
        put(path / "plan.json", encode(plan))
    saved = signed_plan(name)
    if saved["study"] != spec or saved["inputs"] != guides or saved["graph"] != plan["graph"]:
        raise ValueError("Conflicting saved recipe")
    return saved


def signed_plan(name):
    path = folder(name)
    plan = read(path / "plan.json")
    if plan.get("schema") != SCHEMA:
        raise ValueError("Older preview. Prepare the inputs again.")
    if name.startswith("drive_image_"):
        import h3_drive_images
        return h3_drive_images.plan(saved=name,**plan["options"])
    spec = plan["study"]
    args = options(**plan["options"])
    view = args["view"]
    if (spec["view"] != view or view.lower() != name.split("_")[1] or plan["job"] != name
            or args != plan["options"] or bool(plan["anchor"]) != (view != "front")
            or spec["prompt"] != wording(view, args["source"], args["likeness"], args["light"], args["direction"])):
        raise ValueError("Changed camera or job")
    inputs = spec["guides"]
    names = (["front.png", "pose.png"] if view != "front" else
             {"sheet": ["signed.png", "pose.png", "detail.png"],
              "panel": ["panel.png", "pose.png", "detail.png"], "simple": ["signed.png", "pose.png"],
              "local": ["signed.png", "pose.png", "local.png"]}[args["source"]])
    if (inputs != names or spec["angle"] != list(CAMERAS[view]) or spec["size"] != list(SIZES[args["resolution"]])
            or spec["seed"] != args["seed"] or spec["sampler"] != "lcm" or plan["calls"] != 1
            or plan["retries"] != 0 or set(plan["files"]) != set(WORKER)
            or spec["anchor"] != plan["inputs"][inputs[0]] or spec["pose"] != plan["inputs"]["pose.png"]
            or spec.get("lora") or plan["inputs"] != {i: h3.digest(path / "inputs" / i) for i in inputs}
            or graph_hash(graph_for(name, spec)) != plan["graph"]):
        raise ValueError("Plan, ordered references or expected graph changed")
    key = graph_hash(dict(schema=SCHEMA, anchor=plan["anchor"], spec=spec, inputs=plan["inputs"], worker=plan["files"]))
    if name.split("_")[-1] != key[:16]:
        raise ValueError("Plan no longer matches the take")
    return plan


def pins(name):
    extras = SAMPLES if (folder(name) / "samples.json").exists() else TILES if (folder(name) / "tiles.json").exists() else ()
    files = RENDER + MAPS + extras
    return {f: h3.digest(folder(name) / f) for f in files}


def grids(size):
    """Same sensor grids as h3_fields.panels, registered to this camera's actual canvas."""
    w, h = size
    box = [round(v) for v in (w/2-h*.18, h*.135, w/2+h*.18, h*.615)]
    return {"full": dict(box=[0, 0, w, h], input=[1364, 2046], size=[682, 1023]),
            "_crop": dict(box=box, input=[1152, 1536], size=[768, 1024])}


def verified(name, *, maps=False, received=None):
    plan = signed_plan(name)
    path = received or folder(name)
    record = read(path / "receipt.json")
    design = None if plan["study"]["view"]=="image" else h3.DESIGN
    if (record["variant"] != name or record["design"] != design or record["study"] != plan["study"]
            or record["inputs"] != plan["inputs"] or record["size"] != plan["study"]["size"]
            or record["seed"] != plan["study"]["seed"] or record["modelLock"] != plan["files"]["h3-models.json"]
            or record["extensions"] != plan["files"]["h3-turn-models.json"]
            or record["sha256"] != h3.digest(path / "image.png")
            or record["graph"] != h3.digest(path / "graph.json")
            or graph_hash(read(path / "graph.json")) != plan["graph"]):
        raise ValueError("Returned graph, source or image differs from the preview")
    with Image.open(path / "image.png") as im:
        if im.format != "PNG" or list(im.size) != record["size"] or im.mode != "RGB":
            raise ValueError("Expected the original RGB photograph")
        im.verify()
    if maps:
        from h3_field_return import verify_return
        verify_return(record, path, grids(record["size"]))
        work = folder(name) / "measure.json"
        task = read(work) if work.is_file() else {}
        detail = task.get("detail")
        if "offsetWorker" in task or any((path / f).exists() for f in SAMPLES):
            if (task.get("offsetWorker") != offset_worker() or task.get("job") != name
                    or task.get("phase") != "measure" or detail is not True
                    or record["study"]["view"] != "front" or record["size"] != list(h3.SIZE)
                    or any((path / f).exists() for f in TILES)):
                raise ValueError("Check four-offset measurement and matching Detail front")
            import h3_capture_samples
            expected = h3_capture_samples.plan(path, record["sha256"], h3.digest(path / "fields.npz"))
            h3_capture_samples.verify(path, expected)
            return plan
        if detail or any((path / f).exists() for f in TILES):
            if record["size"] != list(h3.SIZE):
                raise ValueError("Extra windows require a Detail capture")
            import h3_sensors
            with __import__("numpy").load(path / "fields.npz", allow_pickle=False) as fields:
                regions = h3_sensors.boxes(h3.SIZE, fields["pose"])
            expected = {}
            for key, box in regions.items():
                if list(box) not in [r["box"] for r in expected.values()]:
                    expected[key] = dict(box=list(box), size=[768,1024], input=[box[2]-box[0],box[3]-box[1]])
            h3_sensors.check(path, dict(image=record["sha256"], fields=h3.digest(path / "fields.npz"),
                                        models=record["extensions"], regions=expected))
    return plan
