"""A signed design sheet made from original captures. No portrait substitution."""

from pathlib import Path
import tempfile
import argparse
import shutil

from cache100 import STORE, REVIEW, exact, photo, verify, valid
from original import node, plan
from edit import h3, POSE, STUDIO
from take_two import ADHESIVE
from turn100 import say, LENS

CHOICE = ("hero", "oneturn", "onefront", "oneside", "oneback", "clear")
BASE = (3328, 4992)
DETAIL = (5632, 8448)


def stitch(a, b, direction="right", gap=8):
    return node(
        "ImageStitch",
        image1=[a, 0],
        image2=[b, 0],
        direction=direction,
        match_image_size=False,
        spacing_width=gap,
        spacing_color="white",
    )


def scale(parent, w, h):
    return node(
        "ImageScale",
        image=[parent, 0],
        width=w,
        height=h,
        upscale_method="lanczos",
        crop="disabled",
    )


def sheet(sources=CHOICE):
    portrait, turn, front, profile, back, scalp = sources
    if len(set(sources)) != 6:
        raise ValueError("Require one original for each role")
    g = {
        tag: node("LoadImage", image=key + ".png")
        for tag, key in zip(
            ("portrait", "turn", "front", "profile", "back", "scalp"),
            sources,
            strict=True,
        )
    }
    g["big"] = scale("portrait", 1696, 2120)
    for k in ("turn", "front", "profile", "back"):
        g[k + "_ref"] = scale(k, 672, 1056)
    g["upper"] = stitch("turn_ref", "front_ref")
    g["lower"] = stitch("profile_ref", "back_ref")
    g["figure"] = stitch("upper", "lower", "down")
    g["sheet"] = stitch("big", "figure")
    return g


def preview(graph, terminal, tag, base=STORE / "interfaces/comfy"):
    """Build the reference with the real capture nodes. Requires no GPU or server."""
    from headless import execute, replay

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        inputs = root / "input"
        inputs.mkdir()
        for item in graph.values():
            if item["class_type"] == "LoadImage":
                name = item["inputs"]["image"]
                key = valid(Path(name).stem)
                verify(key)
                shutil.copyfile(photo(key), inputs / name)
        job = root / "preview"
        graph = dict(
            graph, arch=node("ThrumPlate", image=[terminal, 0], view="portrait")
        )
        execute(base, root, job, graph, cpu=True)
        meta = replay(job)
        image = job / "output" / meta["files"]["arch"]
        return exact(REVIEW / (valid(tag) + ".png"), image.read_bytes())


def compose(text, graph, links, size, seed):
    if any(f"<Picture {i}>" not in text for i in range(1, len(links) + 1)):
        raise ValueError("Assign all reference roles")
    g = h3(text, links, size, seed)
    ports = g["condition"]["inputs"]
    for i, k in enumerate(links, 1):
        del g[f"src{i}"]
        del ports[f"images.image_{i}"]
    for i, k in enumerate(links):
        if k not in graph:
            raise ValueError(k)
        ports[f"images.image_{i}"] = [k, 0]
    return dict(graph, **g)


def observation(key, text, graph, links, sources, size, seed):
    return plan(key, "h3", compose(text, graph, links, size, seed), text, size, sources)


def sheet_prompt():
    return say(
        "The reference sheet in <Picture 1> shows one 36-year-old woman, <Subject 1>. Use the large portrait on the left for her face. The four views on the right show her proportions from different angles.",
        "<Picture 2> shows her exact hairless head. Match this head, ears, bare brow ridges, eyelids, eye colour, forehead lines, freckles and pores, with the same neutral closed mouth.",
        "<Picture 3> is her original three-quarter photograph. Keep this exact physique and natural contours, the same chest, waist, hip proportions and leg length.",
        "Produce ONE single full-length studio photograph of <Subject 1> alone. She stands in a symmetrical A pose facing the camera directly. Perfectly frontal, palms, knees and toes facing the lens.",
        POSE,
        ADHESIVE,
        LENS,
        STUDIO,
        "Single continuous photograph, one person, no panels or writing.",
    )


def full(key, sources=CHOICE, *, size=BASE, seed=12346):
    prompt = sheet_prompt()
    return observation(
        key, prompt, sheet(sources), ["sheet", "scalp", "turn"], sources, size, seed
    )


def bonded(key, sources=CHOICE, *, size=BASE, seed=12346):
    """Same original reference graph and noise, with a planar finish and wider stance."""
    spread = POSE.replace(
        "parallel feet about one foot apart",
        "feet set shoulder-width apart with a clear 25 cm gap of grey background between the parallel feet, both heels directly below the shoulders",
    )
    plain = (
        "She wears three pieces of opaque matte cobalt-blue adhesive swimwear, absolutely flat against her skin like a thin printed transfer. "
        "Two separate, seamless and unpadded stick-on swim cups, each fully covering one breast. "
        "Full front and full back adhesive swim briefs, high-cut, with narrow flush sides. "
        "The solid blue panels follow the natural weight and contours exactly, seamless as a printed stripe. No visible stitching, outline, piping, elastic, straps, supporting bands or lift."
    )
    text = sheet_prompt().replace(POSE, spread).replace(ADHESIVE, plain)
    return observation(
        key, text, sheet(sources), ["sheet", "scalp", "turn"], sources, size, seed
    )


def complete(sources=CHOICE, *, size=BASE, seed=12346):
    """Emit the production graph without submitting it. All branches share one front."""
    from wire import trellis

    g = compose(sheet_prompt(), sheet(sources), ["sheet", "scalp", "turn"], size, seed)
    del g["save"]
    # Avoid a collision with the source photo named "front".
    g["source_front"] = g.pop("front")
    g["front_ref"]["inputs"]["image"] = ["source_front", 0]
    g["front"] = node("ThrumPlate", image=["decode", 0], view="front")
    g["fields"] = node("ThrumFields", front=["front", 1])
    g.update(trellis())
    return g


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--preview", action="store_true")
    cli.add_argument("--name", default="design")
    cli.add_argument("--detail", action="store_true")
    cli.add_argument("--plan")
    args = cli.parse_args()
    for k in CHOICE:
        if verify(k)["size"] != (
            [2048, 2560] if k in (CHOICE[0], CHOICE[-1]) else [1344, 2112]
        ):
            raise ValueError("Check layout")
    if args.preview:
        print(preview(sheet(), "sheet", args.name))
    if args.plan:
        print(full(valid(args.plan), size=DETAIL if args.detail else BASE))
