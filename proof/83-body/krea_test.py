"""Orla from Ciara v6 A8, plus an independent adult control."""

from krea import graph, INPUT, digest
from krea_ciara import a8_text
from krea_depth import CAMERAS, guide
from h3 import PORTRAIT

ANGLES = dict(
    front=(0, 0),
    quarter=(45, 0),
    rightquarter=(-45, 0),
    rear=(180, 0),
    right=(-90, 0),
    profile=(90, 0),
    backleft=(135, 0),
    backright=(-135, 0),
    high=(45, 40),
    under=(135, -50),
)
CAMERAS.update(ANGLES)
WORDS = {
    0: "straight front, facing the lens",
    45: "front three-quarter facing left",
    90: "strict left-facing profile",
    135: "back three-quarter facing away to the left",
    180: "direct rear, facing away, face hidden",
}


def prompt(view, other=False):
    yaw, pitch = CAMERAS[view]
    angle = WORDS[abs(yaw)]
    if yaw < 0:
        angle = angle.replace("left", "right")
    camera = "at hip level"
    if pitch < 0:
        camera = "below both feet looking steeply up at the soles of her feet and underside of her chin"
    elif pitch > 0:
        camera = "high above her head looking steeply down at the top of her scalp"
    identity = (
        "A forty-year-old woman with deep brown skin, an angular oval face, dark brown eyes and high cheekbones."
        if other
        else "A woman of twenty-two with pale Irish skin and fine freckles. "
        + (
            a8_text().split("unretouched. ")[1].split("Natural auburn")[0]
            if abs(yaw) < 135
            else ""
        )
    )
    return (
        f"Full-length colour photograph, {angle} view. The camera is {camera}. "
        "Completely bald woman with smooth hairless scalp, exposed ears and bare brows, "
        "in a plain opaque matte cobalt blue high neck one-piece competition swimsuit. "
        "She stands barefoot, legs apart, both arms down and out, palms forward, all fingers splayed. "
        "Entire body including hands and feet inside the frame. "
        + identity
        + " Photometric scanning booth, perfectly flat shadowless illumination from all directions, "
        "uniform light grey background, even skin colour, sharp natural skin texture. Canon EOS R5, 85mm lens."
    )


def trial(name, view, mode="depth", other=False, w=768, h=1344, **kw):
    guide(view)
    graph(
        name,
        view,
        mode,
        height=h,
        width=w,
        seed=707,
        wan=True,
        steps=8,
        prompt=prompt(view, other),
        **kw,
    )


if __name__ == "__main__":
    assert digest(INPUT / "target.png") == PORTRAIT
    graph(
        "auburn",
        mode="plain",
        height=1280,
        width=1024,
        seed=707,
        wan=True,
        steps=12,
        prompt=a8_text(),
    )
    trial("testfront", "front")
    trial("testlow", "low")
    trial("barelow", "low", "plain")
    graph(
        "barehead",
        mode="edit",
        ref="target",
        height=1280,
        width=1024,
        seed=707,
        wan=True,
        steps=8,
        prompt="Make her completely bald with a smooth bare scalp and bare ears, looking straight at the camera in flat shadowless studio lighting, wearing a cobalt blue crew neck shirt.",
    )
    graph(
        "portraitwide",
        mode="edit",
        ref="target",
        height=1792,
        width=1024,
        seed=707,
        wan=True,
        steps=8,
        prompt="Full-length photograph of her completely bald in an opaque blue athletic one-piece swimsuit standing barefoot in a low A pose with palms open against a flat grey backdrop in shadowless studio light.",
    )
    graph(
        "auburnhi",
        mode="plain",
        height=2560,
        width=2048,
        seed=707,
        wan=True,
        steps=12,
        prompt=a8_text(),
    )


def capture(view, other=False):
    yaw, pitch = CAMERAS[view]
    direction = WORDS[abs(yaw)]
    if yaw < 0:
        direction = direction.replace("left", "right")
    camera = "camera level with her hips"
    if pitch > 0:
        camera = "top down view of her bare skull, camera looking down from the ceiling"
    if pitch < 0:
        camera = "worm's-eye view through transparent glass underneath, looking up at the soles of her feet, underside of her hands and chin"
    subject = (
        "A bald forty year old woman with warm dark brown skin and angular features."
        if other
        else "A bald twenty-two year old woman with fair freckled skin."
    )
    detail = (
        ""
        if abs(yaw) > 90
        else (
            "Dark eyes, long narrow face and high cheekbones."
            if other
            else "Soft round face, full cheeks, straight nose, large green eyes, cupid's bow lips, fine freckles, calm closed mouth."
        )
    )
    return (
        subject
        + " She has alopecia universalis, a completely hairless smooth naked scalp from her forehead over the shiny round dome of her skull down to her neck, absent eyebrows and bare eyelids. "
        f"Full length medical scan photograph, {direction}, {camera}. "
        "She wears a matte opaque blue one-piece athletic swimsuit, legs apart and arms spread diagonally with fingers open. "
        + detail
        + " Even ambient illumination from the entire sphere including below, shadowless cross polarized studio photography. Isolated against solid uniform light grey, floating in empty space. Sharp natural skin texture."
    )


def take(name, view, other=False, w=768, h=1344, **kw):
    guide(view)
    graph(
        name,
        view,
        "depth",
        height=h,
        width=w,
        seed=707,
        wan=True,
        steps=8,
        prompt=capture(view, other),
        **kw,
    )


if __name__ == "__main__":
    for view in ("front", "under", "profile"):
        take("probe" + view, view)
    if (INPUT.parent / "barehead.png").exists():
        head = INPUT.parent / "barehead.png"
        assert (
            digest(head)
            == "6f2de2ff7546ffd8fd993cb75e27447008b4b73a366315c2add0bbe37720a6fb"
        )
        (INPUT / "barehead.png").write_bytes(head.read_bytes())
        for view in ["front", "under"]:
            trial("ground" + view, view, "ground", ref="barehead", **{})
    take("negative", "front", cfg=1.8)
    take("weaker", "front", strength=0.72, cfg=1.55)
    take("negativeback", "under", cfg=1.8)


def short(view, other=False):
    subject = (
        "dark-skinned middle-aged woman"
        if other
        else "young adult Irish woman with freckles and green eyes"
    )
    return (
        f"A full body studio photograph of a completely bald {subject} with a smooth bald head. "
        "Her head is freshly shaved to the skin. She is wearing an opaque navy blue one-piece swimsuit. "
        + prompt(view).split("view. ")[0].replace("Full-length colour photograph, ", "")
        + " view. "
        "Soft uniform white ambient light, flat lighting, neutral grey seamless background."
    )


if __name__ == "__main__":
    for seed in [707, 42204, 708]:
        graph(
            "short" + str(seed),
            "front",
            "depth",
            height=1344,
            width=768,
            seed=seed,
            wan=True,
            steps=8,
            prompt=short("front"),
        )
