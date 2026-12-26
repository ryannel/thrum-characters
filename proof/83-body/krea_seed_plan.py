"""Freeze the low-resolution trials before a single bounded Krea session."""

import argparse
from krea_camera import LORA, instruction, CAMERAS, digest, verify
from krea_portrait import QW, WAN, node
from krea_project import cue
from krea_seed_guide import filename, check
from krea_switch import switches, hair, build, save, ROOT, FIRST, INPUT
from krea_review import bank

CAMERA_WIDTH = 768
PILOTS = {
    "clay": ("plain", 0.40),
    "faint": ("pose", 0.285),
    "model": ("pose", 0.445),
    "face": ("photo", 0.445),
    "strong": ("pose", 0.565),
}
BODIES = {"figure": 0.475, "subject": 0.565}
VIEWS_TEST = ("front", "lowleft", "quarter")


def message(v, head, kind):
    text = cue(v, kind == "slim")
    if kind == "fit":
        text = text.replace(
            "Same 22-year-old adult woman, fully bald, entirely bare eyebrows and eyelids, light natural freckles.",
            "Same completely bald 22-year-old Northern Irish woman with a fit curvy build, pale skin, fine freckles continuing across a bare scalp. Smooth brow bones and completely bare eyelid margins. Green eyes, full lips together in a faint smile.",
        )
    if not head:
        text = "Full length, both hands open with fingers spread apart. " + text
    return instruction(
        v,
        text.replace(
            "Soft even fill light against grey.",
            "Shadowless frontal flash under a white diffusion dome. Even neutral grey background.",
        ),
    )


def frame(v, head, kind, mode, strength):
    if (
        v not in CAMERAS
        or kind not in ("fit", "slim")
        or mode not in ("plain", "pose", "photo")
        or not 0.1 <= strength <= 0.65
    ):
        raise ValueError("Check seed trial")
    if mode == "photo" and (kind != "fit" or not head):
        raise ValueError("Photo pilot is for O only")
    g = build(message(v, head, kind), 606 if kind == "fit" else 733)
    g["start"] = node("LoadImage", image=filename(v, head, kind, "start"))
    g["vae"] = node("VAELoader", vae_name=QW)
    g["wan"] = node("VAELoader", vae_name=WAN)
    g["decode"]["inputs"]["vae"] = ["wan", 0]
    g["latent"] = node("VAEEncode", pixels=["start", 0], vae=["vae", 0])
    g["sampler"]["inputs"]["denoise"] = strength
    if mode == "plain":
        return g
    g["adapter"] = node(
        "Krea2AnyglesLoadLoRA", model=["base", 0], lora_name=LORA, strength=1.0
    )
    g["guide"] = node("LoadImage", image=filename(v, head, kind, "guide"))
    g["source"] = node(
        "LoadImage",
        image="studyseed606.png"
        if mode == "photo"
        else filename("front", head, kind, "start"),
    )
    g["positive"] = node(
        "Krea2AnyglesEncode",
        clip=["clip", 0],
        vae=["vae", 0],
        prompt=message(v, head, kind),
        source=["source", 0],
        target_normal=["guide", 0],
        reference_max_edge=512,
        vlm_reference=True,
    )
    g["negative"] = node("CLIPTextEncode", clip=["clip", 0], text="")
    if not head:
        g["spatial"] = node(
            "Krea2AnyglesLoadLoRA", model=["base", 0], lora_name=LORA, strength=0.86
        )
    g["patch"] = node(
        "Krea2AnyglesModelPatch",
        model=["adapter", 0],
        anygles_control=["positive", 1],
        anygles_projection=["adapter" if head else "spatial", 1],
        kv_cache=True,
    )
    g["sampler"]["inputs"]["model"] = ["patch", 0]
    return g


def staged():
    return {
        "light": switches(),
        "hair": hair(),
        "cameras": {
            k + v: frame(v, True, "fit", method, d)
            for k, (method, d) in PILOTS.items()
            for v in VIEWS_TEST
        },
        "bodies": {
            k + v: frame(v, False, "fit", "pose", d)
            for k, d in BODIES.items()
            for v in ("front", "lowright")
        },
        "reverse": {
            k + v: frame(v, True, "slim", "pose", 0.47)
            for k, v in (("dark", "front"), ("dark", "topright"))
        },
    }


def full(choice):
    """Two figure shapes and independent head and body cameras on both runs."""
    if choice["portrait"] not in PILOTS or choice["figure"] not in BODIES:
        raise ValueError("Pick a measured pilot")
    record = {}
    for run in ("one", "two"):
        for head in (False, True):
            for who, kind in (("a", "fit"), ("b", "slim")):
                key = run + who + ("head" if head else "body")
                recipe = (
                    PILOTS[choice["portrait"]]
                    if head
                    else ("pose", BODIES[choice["figure"]])
                )
                if head and who == "b":
                    recipe = ("pose", 0.47)
                record[key] = {key + v: frame(v, head, kind, *recipe) for v in CAMERAS}
    return record


def freeze(record, filename):
    index = {}
    for category, graphs in record.items():
        for n, g in graphs.items():
            save(n, g)
            entries = {
                row["inputs"]["image"]
                for row in g.values()
                if row["class_type"] == "LoadImage"
            }
            if n in index:
                raise ValueError(n)
            index[n] = dict(
                group=category,
                graph=digest(ROOT / (n + ".json")),
                inputs={p: digest(INPUT / p) for p in sorted(entries)},
            )
    data = bank.encode(index)
    destination = ROOT / filename
    if destination.exists():
        if destination.read_bytes() != data:
            raise ValueError("Different plan " + filename)
    else:
        with destination.open("xb") as f:
            f.write(data)
    for k, g in record.items():
        print(k, " ".join(g))


def plan(choice=None):
    raw = check()
    control = verify("controlfront")
    if set(control["inputs"]) != {"depthopenfront.png"}:
        raise ValueError("Check control")
    path = INPUT / "studyseed606.png"
    if not path.exists():
        with path.open("xb") as f:
            f.write((FIRST / "casto606.png").read_bytes())
    if digest(path) != raw["photo"]:
        raise ValueError("Original candidate changed")
    if choice is None:
        freeze(staged(), "draft.json")
    else:
        record = full(choice)
        select = ROOT / "settings.json"
        if not select.exists():
            with select.open("xb") as f:
                f.write(bank.encode(choice))
        if bank.read(select) != choice:
            raise ValueError("Prior selection")
        freeze(record, "runs.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--focus", action="store_true")
    cli.add_argument("--portrait", choices=PILOTS)
    cli.add_argument("--figure", choices=BODIES)
    args = cli.parse_args()
    if args.focus:
        from krea_switch import flash_trials, silhouette_trials

        freeze({"focus": {**flash_trials(), **silhouette_trials()}}, "focus.json")
    else:
        plan(
            dict(portrait=args.portrait, figure=args.figure)
            if args.portrait or args.figure
            else None
        )
