"""One localised Krea edit. Keep the unedited full-body frame and camera."""

from krea_open import VIEWS, body, POSES, scene
from krea import HOME, INPUT, json, digest
import numpy as np


def crop(view):
    xyz, _ = body(*POSES["open"])
    _, q, _, _ = scene(xyz, VIEWS[view], 768)
    skull = q[xyz[:, 1] > 6.45, :2]
    side = 256
    x, y = np.rint((skull.min(0) + skull.max(0)) / 2 - side / 2).astype(int)
    return int(np.clip(x, 0, 768 - side)), int(np.clip(y, 0, 1152 - side)), side


def plan(view, flat=False):
    name = "orla" + view
    image = HOME / (name + ".png")
    if digest(image) != (HOME / (name + ".sha")).read_text():
        raise ValueError(name)
    (INPUT / (name + ".png")).write_bytes(image.read_bytes())
    graph = json.loads((HOME / "barehead.json").read_bytes())
    x, y, s = crop(view)
    graph["photo"] = dict(class_type="LoadImage", inputs=dict(image=name + ".png"))
    graph["window"] = dict(
        class_type="ImageCrop",
        inputs=dict(image=["photo", 0], width=s, height=s, x=x, y=y),
    )

    def resize(src, w):
        return dict(
            class_type="ImageScale",
            inputs=dict(
                image=[src, 0],
                width=w,
                height=w,
                upscale_method="lanczos",
                crop="disabled",
            ),
        )

    graph["ref"] = resize("window", 768)
    graph["latent"]["inputs"].update(width=768, height=768)
    graph["positive"]["inputs"]["prompt"] = (
        "Remove all hair and eyebrows, leaving a smooth completely bald scalp and bare skin, keeping the identical pose, face, camera angle and background."
    )
    if flat:
        graph["positive"]["inputs"]["prompt"] = (
            "Remove her hair and brows completely and relight her face and neck with bright flat frontal fill from all sides and below, eliminating every shadow including beneath the chin, retain facial proportions and skin freckles."
        )
    graph["patch"]["inputs"]["ref_boost"] = 1.0
    graph["small"] = resize("decode", s)
    graph["solid"] = dict(
        class_type="SolidMask", inputs=dict(value=1.0, width=s, height=s)
    )
    graph["blend"] = dict(
        class_type="FeatherMask",
        inputs=dict(mask=["solid", 0], left=35, right=35, top=16, bottom=50),
    )
    graph["result"] = dict(
        class_type="ImageCompositeMasked",
        inputs=dict(
            destination=["photo", 0],
            source=["small", 0],
            mask=["blend", 0],
            x=x,
            y=y,
            resize_source=False,
        ),
    )
    graph["save"]["inputs"].update(images=["result", 0], filename_prefix="scalp" + view)
    prefix = "fill" if flat else "scalp"
    graph["save"]["inputs"]["filename_prefix"] = prefix + view
    path = HOME / (prefix + view + ".json")
    plan = json.dumps(graph, indent=2) + "\n"
    if path.exists() and path.read_text() != plan:
        raise ValueError(view)
    path.write_text(plan)


if __name__ == "__main__":
    import sys

    for view in sys.argv[1:]:
        plan(view)


def relight(view):
    from krea import graph

    ref = "scalp" + view
    image = HOME / (ref + ".png")
    if digest(image) != (HOME / (ref + ".sha")).read_text():
        raise ValueError(ref)
    (INPUT / image.name).write_bytes(image.read_bytes())
    graph(
        "even" + view,
        mode="edit",
        ref=ref,
        width=768,
        height=1152,
        seed=707,
        wan=True,
        steps=8,
        boost=2.0,
        prompt="Relight her with absolutely even flat omnidirectional diffuse studio fill, lifting every shadow on her face, under her chin and on her body to produce a shadow-free albedo photograph. Keep her exact posture and proportions.",
    )


if __name__ == "__main__" and not sys.argv[1:]:
    plan("front", flat=True)
    relight("front")


def albedo():
    from krea import graph

    for name, prompt, boost in [
        (
            "matte",
            "Convert this photograph to an unlit flat diffuse albedo texture pass, retaining original colours with every shadow and highlight removed from her skin and swimsuit.",
            1.0,
        ),
        (
            "ring",
            "Photograph her in a bright white light tent with full frontal ring flash, equal white fill from the left and right, fill below her chin. Preserve her facial features, pose, skin colour and clothing.",
            1.0,
        ),
        (
            "diffuse",
            "Convert this photograph to an unlit flat diffuse albedo texture pass, retaining original colours with every shadow and highlight removed from her skin and swimsuit.",
            0.55,
        ),
    ]:
        graph(
            name,
            mode="edit",
            ref="scalpfront",
            width=768,
            height=1152,
            seed=707,
            wan=True,
            steps=8,
            boost=boost,
            prompt=prompt,
        )


if __name__ == "__main__" and not sys.argv[1:]:
    albedo()

if __name__ == "__main__" and not sys.argv[1:]:
    from krea import graph
    from krea_test import capture

    graph(
        "refined",
        width=2048,
        height=3072,
        seed=707,
        wan=True,
        steps=6,
        start="scalpfront",
        denoise=0.2,
        prompt=capture("front").replace(
            "arms spread diagonally", "elbows bent and hands held forward"
        ),
    )
