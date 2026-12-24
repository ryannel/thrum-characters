"""An original, fictional adult. Direct Krea 2 Turbo, one text input and one decode."""

import argparse
from cache100 import folder, write, digest, pin, verify, exact


def node(kind, **inputs):
    return dict(class_type=kind, inputs=inputs)


def krea(text, size, seed, steps):
    w, h = size
    return dict(
        base=node(
            "UNETLoader",
            unet_name="krea2_turbo_fp8_scaled.safetensors",
            weight_dtype="default",
        ),
        clip=node("CLIPLoader", clip_name="qwen3vl_4b_bf16.safetensors", type="krea2"),
        vae=node("VAELoader", vae_name="wan_2.1_vae.safetensors"),
        latent=node("EmptyLatentImage", width=w, height=h, batch_size=1),
        positive=node("CLIPTextEncode", clip=["clip", 0], text=text),
        negative=node("ConditioningZeroOut", conditioning=["positive", 0]),
        sampler=node(
            "KSampler",
            model=["base", 0],
            positive=["positive", 0],
            negative=["negative", 0],
            latent_image=["latent", 0],
            seed=seed,
            steps=steps,
            cfg=1.0,
            sampler_name="euler",
            scheduler="simple",
            denoise=1.0,
        ),
        decode=node("VAEDecode", samples=["sampler", 0], vae=["vae", 0]),
        save=node("SaveImage", images=["decode", 0], filename_prefix="cast"),
    )


def plan(key, model, graph, text, size, inputs=()):
    if any(x % 32 for x in size):
        raise ValueError(size)
    if len(set(inputs)) != len(inputs) or key in inputs:
        raise ValueError("Check inputs")
    deps = {k: verify(k)["sha"] for k in inputs}
    write(pin(key), graph)
    exact(folder(key) / "request.txt", (text + "\n").encode())
    write(
        folder(key) / "plan.json",
        dict(model=model, size=list(size), sha=digest(pin(key)), inputs=deps),
    )
    return key


VIEWS = {
    "front": "She faces the camera squarely, front view.",
    "turn": "Three-quarter view facing right, her gaze settled on a distant point off to the right.",
    "side": "Strict side profile facing right, only her right eye visible, looking into the distance to the right.",
    "backturn": "Rear three-quarter view facing right, back to the camera, face turned away.",
    "back": "Back view, facing directly away from the camera, face hidden.",
}
WEAR = "She wears a plain opaque cobalt blue two-piece sports swimsuit, a close-fitting unpadded athletic swim top with full bust coverage and matching full-coverage low-rise swim briefs."
BODY = [
    "She has a striking curvy hourglass figure with a very full heavy bust, strong shoulders, a defined waist, broad hips, a very full rounded seat and strong soft thighs.",
    "Her build is voluptuous and strong. She has a large naturally low-set bust on a narrow ribcage, a trim waist, a little softness across her lower abdomen, wide hips, a large round bottom and substantial thighs tapering to narrow ankles.",
    "She is a full-figured woman with a prominent full bust, narrow waist, soft belly, wide pelvis, pronounced rounded buttocks and shapely powerful legs.",
]
FACE = [
    "An exceptionally beautiful woman with a heart-shaped face, high wide cheekbones, deep-set hazel-green eyes with fine radiating lines at the corners, arched dark brows, a strong straight nose and full lips at rest.",
    "Her attractive face is a broad oval, with prominent cheekbones, olive green almond eyes, dark expressive eyebrows, a softly squared jaw, a straight nose and a full rose-coloured mouth resting gently closed.",
]
HAIR = "Rich dark chestnut hair gathered in a small low bun, ears visible."
SKIN = "Warm light olive skin with scattered small cinnamon freckles over the nose and shoulders. The skin is unretouched, with pores, tiny changes in colour, faint smile lines, fine forehead creases and soft down catching the light."
LIGHT = "Soft daylight from a tall window to camera left fills the room, against an unbroken warm grey wall. Natural colour and fine-grained detail in a full-frame raw photograph."


def words(crop, view, b=0, f=0, mirror=False):
    portrait = crop == "head"
    if portrait:
        lead = "Close portrait of a thirty-six-year-old woman in a cobalt blue swimsuit, framed from just above her hair to her shoulders with a level 85 mm lens."
        framed = (
            "Her head is turned in the same direction as her shoulders."
            if view == "side"
            else ""
        )
    else:
        lead = "Full length fitting photograph of a thirty-six-year-old woman in a cobalt blue two-piece sports swimsuit, taken from hip height with a level 70 mm lens."
        framed = "She stands straight and naturally, arms relaxed a little away from her sides, feet slightly apart. All of her is in frame from her hair to her bare feet on the floor, with space above and below."
    direction = VIEWS[view]
    if mirror:
        direction = direction.replace("right", "left")
    visible = not view.startswith("back")
    return " ".join(
        x
        for x in (
            lead,
            direction,
            framed,
            FACE[f] if visible else "",
            HAIR,
            WEAR if not portrait else "",
            BODY[b] if not portrait else "",
            SKIN
            if visible
            else "Unretouched skin texture with light freckles on her shoulders, warm light olive skin.",
            "There is a slight natural asymmetry in her eyes and the corners of her mouth. No makeup."
            if visible
            else "",
            LIGHT,
        )
        if x
    )


def frame(
    name, crop="body", view="front", b=0, f=0, seed=707, full=False, mirror=False
):
    size = (
        ((2048, 2560) if full else (1024, 1280))
        if crop == "head"
        else ((1536, 2688) if full else (1024, 1792))
    )
    t = words(crop, view, b, f, mirror)
    return plan(name, "krea", krea(t, size, seed, 12 if full else 8), t, size)


def draft():
    return [frame("build" + str(j), b=j) for j in range(len(BODY))] + [
        frame("portrait" + str(j), "head", f=j) for j in range(len(FACE))
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("group", choices=["draft"])
    a = cli.parse_args()
    print(" ".join(draft()))
