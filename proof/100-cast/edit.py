"""MiniMax H3 Image edits. Each result depends on listed generated frames."""

from cache100 import PARENT, read
from original import node, plan
from pathlib import Path


def h3(text, inputs, size, seed=12346):
    if (
        any(f"<Picture {i}>" not in text for i in range(1, len(inputs) + 1))
        or not inputs
    ):
        raise ValueError("Assign a role to every input")
    files = {
        Path(x).parent.name: Path(x).name
        for x in read(PARENT / "h3-models.json")["files"]
    }
    g = dict(
        base=node(
            "UNETLoader", unet_name=files["diffusion_models"], weight_dtype="default"
        ),
        clip=node(
            "CLIPLoader",
            clip_name=files["text_encoders"],
            type="minimax",
            device="default",
        ),
        vae=node("VAELoader", vae_name=files["vae"]),
    )
    pics = {}
    for i, k in enumerate(inputs, 1):
        g[f"src{i}"] = node("LoadImage", image=k + ".png")
        pics[f"images.image_{i}"] = [f"src{i}", 0]
    g.update(
        condition=node(
            "MiniMaxH3ImageConditioning",
            clip=["clip", 0],
            vae=["vae", 0],
            prompt=text,
            width=size[0],
            height=size[1],
            **pics,
        ),
        algorithm=node("SamplerLCM", s_noise=1.1, s_noise_end=0.9, noise_clip_std=0.0),
        guide=node("BasicGuider", model=["base", 0], conditioning=["condition", 0]),
        schedule=node(
            "BasicScheduler",
            model=["base", 0],
            scheduler="simple",
            steps=6,
            denoise=1.0,
        ),
        noise=node("RandomNoise", noise_seed=seed),
        sampler=node(
            "SamplerCustomAdvanced",
            noise=["noise", 0],
            guider=["guide", 0],
            sampler=["algorithm", 0],
            sigmas=["schedule", 0],
            latent_image=["condition", 1],
        ),
        decode=node("VAEDecode", samples=["sampler", 0], vae=["vae", 0]),
        save=node("SaveImage", images=["decode", 0], filename_prefix="cast"),
    )
    return g


def edit(name, text, inputs, size, seed=12346):
    return plan(name, "h3", h3(text, inputs, size, seed), text, size, inputs)


COVER = "She wears a smooth opaque cobalt blue two-piece sports swimsuit with a simple unpadded athletic swim top fully covering both breasts, and matching full-coverage swim briefs that fully cover the pelvis and seat. Plain solid blue, no pattern or trim, very thin, seamless, fitted closely without squeezing or lifting."
BALD = "She is completely hairless. Remove all head hair, the bun, eyebrows and eyelashes. Reveal the entire smooth rounded skull, both temples and ears, bare skin across the brows and clean bare eyelid margins. A natural unbroken transition from forehead over the scalp."
FEATURES = "Keep the distinctive shape of her eyes, irises, nose, cheeks, jawline and lips, her age and all specific fine skin details. Retain the positions and sizes of her individual freckles, pores, the fine creases on her forehead and at the corners of her eyes."
STUDIO = "The background is an unbroken pale grey field. Large diffuse light from all directions fills the eye sockets, under the nose and under the chin. Natural skin colour with subtle variations in tone and soft form shading. Unretouched, focused colour photograph."
POSE = "Her whole body is upright, head level in line with her torso, looking straight ahead in the direction she faces. Both straight arms reach out to the sides at 32 degrees from vertical, wrists straight, palms facing forward, long relaxed fingers clearly separated and thumbs apart. Legs straight, weight evenly distributed, parallel feet about one foot apart, toes forward, heels at the same height. Include every fingertip and her entire head and both bare feet, with a little margin around her."
BUILD = "Keep her exact adult proportions, her very full naturally weighted bust with its original projection and lower curve, her waist and abdomen, wide hips, rounded full seat, thigh volume and leg length."


def headshot(name, source, light=False, size=(2048, 2560), seed=12345):
    prompt = " ".join(
        [
            "The thirty-six-year-old woman in <Picture 1> is <Subject 1>. Edit this portrait of <Subject 1> in place.",
            BALD,
            FEATURES,
            "Keep her expression, mouth closure, gaze, head orientation and framing identical. Keep the blue swimsuit.",
            STUDIO
            if light
            else "Keep the exact original camera and light. Restore the background behind the former hair.",
        ]
    )
    return edit(name, prompt, [source], size, seed)
