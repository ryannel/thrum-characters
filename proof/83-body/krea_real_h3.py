"""Image-to-image controls on the same returned Turbo source, using MiniMax H3 Image."""

from pathlib import Path
from krea_fit import HERE, node, read, exact, digest
from krea_real_pod import ROOT, INPUT

BIND = "The adult woman in <Picture 1> is <Subject 1>."
SAME = (
    "Preserve the exact face, age, proportions, green irises, nose, cheeks, closed smile and individual facial freckles of <Subject 1>. "
    "Keep her head angle, crop, camera position, wall and photographic skin texture unchanged."
)
MINIMAL = "In the target portrait of <Subject 1>, replace only the pearl stud with a tiny plain silver stud. Keep her copper hair, eyebrows, eyelashes and the original lighting."
REMOVE = (
    "In this photograph, give <Subject 1> total alopecia universalis. Remove all the scalp hair, eyebrows and eyelashes. "
    "Show her entire smooth bare scalp with a natural rounded skull, clear temples and exposed ears. "
    "Bare skin covers the brow bones, both eyelid margins are clean bare skin. The fine freckles on the forehead thin out gradually over the crown. "
    "The original off-white wall, neck and shoulders become visible where the hair was."
)
LIGHT = (
    "Relight the portrait with perfectly uniform, diffuse, cross-polarized illumination from every direction including below. "
    "Both cheeks, her temples, eye sockets, under the nose, beneath her chin and the front of her neck are evenly filled with light. "
    "Flat matte skin, even colour, an unshaded off-white wall."
)
EDIT = {
    "small": " ".join([BIND, MINIMAL, SAME]),
    "alopecia": " ".join(
        [BIND, REMOVE, SAME, "Keep exactly the original light and colour."]
    ),
    "even": " ".join([BIND, REMOVE, SAME, LIGHT]),
    "light": " ".join(
        [BIND, SAME, "Keep her original hair, lashes and brows intact.", LIGHT]
    ),
    "bare": " ".join(
        [
            BIND,
            "Photograph <Subject 1> as a completely hairless adult with a smooth bald head. The eyebrows are gone, and the bare eyelids have no eyelashes at all. The forehead and temples blend into her bare scalp with fine irregular freckles extending continuously over it. Her ears and neck are fully visible.",
            SAME,
            LIGHT,
        ]
    ),
    "face": " ".join(
        [
            BIND,
            "The face of the adult woman in <Picture 2> is <Subject 2>. The target is a single head-to-toe photograph. Give <Subject 1> precisely the face of <Subject 2>, her eye shape, soft full cheeks, nose, very full rose lips, fine freckles, and gentle closed-mouth smile. Keep the haircut and direction of the head and eyes in <Picture 1>. Preserve the exact build, bust, waist, legs, hands, opaque teal tank and shorts, position, lighting, background and full-length framing of <Picture 1>.",
        ]
    ),
}


def transfer(n, write):
    q = ROOT / (n + ".png")
    row = read(q.with_suffix(".receipt"))
    src = read(q.with_suffix(".json"))
    if digest(q) != row["photo"] or digest(q.with_suffix(".json")) != row["graph"]:
        raise ValueError("Check original " + n)
    if src["base"]["inputs"]["unet_name"] not in (
        "krea2_turbo_fp8_scaled.safetensors",
        "krea2_turbo_bf16.safetensors",
    ):
        raise ValueError("Use only generated vanilla Turbo images")
    name = "studyqsource_" + n + ".png"
    exact(INPUT / name, q.read_bytes(), write)
    return name


def graph(names, write, prompt, size, mode="lcm", seed=12345):
    if any(v % 32 for v in size):
        raise ValueError(size)
    if len(names) > 2 or not (1 <= len(names) or "<Picture" not in prompt):
        raise ValueError("Check references")
    h = read(HERE / "h3-models.json")
    files = {Path(p).parent.name: Path(p).name for p in h["files"]}
    g = {
        "base": node(
            "UNETLoader", unet_name=files["diffusion_models"], weight_dtype="default"
        ),
        "clip": node(
            "CLIPLoader",
            clip_name=files["text_encoders"],
            type="minimax",
            device="default",
        ),
        "vae": node("VAELoader", vae_name=files["vae"]),
    }
    pics = {}
    for i, n in enumerate(names, 1):
        if f"<Picture {i}>" not in prompt:
            raise ValueError("Missing subject binding")
        g[f"subject{i}"] = node("LoadImage", image=transfer(n, write))
        pics[f"images.image_{i}"] = [f"subject{i}", 0]
    g["condition"] = node(
        "MiniMaxH3ImageConditioning",
        clip=["clip", 0],
        vae=["vae", 0],
        prompt=prompt,
        width=size[0],
        height=size[1],
        **pics,
    )
    if mode == "lcm":
        g["algorithm"] = node(
            "SamplerLCM", s_noise=1.1, s_noise_end=0.9, noise_clip_std=0.0
        )
    else:
        recipe = {
            "spectral": "spectral 6 (fast, highest likeness)",
            "texture": "spectral + texture 8 (richest detail)",
            "classic": "texture 8 (v1.1 classic)",
        }[mode]
        g["algorithm"] = node(
            "H3RealismSampler",
            mode=recipe,
            eta=0.65 if mode == "classic" else 0.85,
            spectral_cutoff=0.25,
            hf_scale=1.0,
            detail=0.07,
            texture_from=0.55,
        )
    g["guide"] = node("BasicGuider", model=["base", 0], conditioning=["condition", 0])
    g["schedule"] = node(
        "BasicScheduler", model=["base", 0], scheduler="simple", steps=6, denoise=1.0
    )
    g["noise"] = node("RandomNoise", noise_seed=seed)
    g["sampler"] = node(
        "SamplerCustomAdvanced",
        noise=["noise", 0],
        guider=["guide", 0],
        sampler=["algorithm", 0],
        sigmas=["schedule", 0],
        latent_image=["condition", 1],
    )
    g["decode"] = node("VAEDecode", samples=["sampler", 0], vae=["vae", 0])
    g["save"] = node("SaveImage", images=["decode", 0], filename_prefix="private")
    return g


SCAN = (
    "The adult woman of twenty-two in <Picture 1> is <Subject 1>. The target image is a single unretouched technical studio photograph of <Subject 1> facing directly forward, with the head upright, eyes level, both ears fully visible and her entire head and neck centred against solid pale grey. "
    "Keep her exact eye shape, green irises, nose, jaw, full pink lips, cheek colour and fine individual skin marks. Her lips rest gently together. "
    "She has complete alopecia universalis, a smooth bald head, bare skin where the eyebrows used to be, and clean eyelids completely free of eyelashes. "
    "Fine irregular pale freckles extend from the forehead across the temples, crown and sides of the skull. "
    "The portrait is lit inside a luminous white sphere. Even matte frontal light at the lens, equal diffuse fill from the left, right, ceiling and directly underneath. Her neck under the jaw, both cheeks and both ears are as brightly lit as her forehead. "
    "A flat shadowless colour capture, fine natural skin texture. The top of her dark teal crewneck shirt is visible at the bottom of the picture."
)
ALBEDO = (
    "The adult woman in <Picture 1> is <Subject 1>. The target image is one diffuse albedo photograph of <Subject 1> under flat, perfectly uniform illumination with all shading removed. Light grey background. "
    "Preserve the exact crop, pose, face outline, green irises, mouth, nose and expression of <Subject 1>. "
    "Completely remove all of her hair including both eyebrows and every eyelash. She has clean bare eyelid margins. Her scalp is smooth, exposed from her forehead to the back of her head. Ears are fully visible. "
    "The same natural tiny freckles are scattered continuously all the way up over the dome of her scalp with no visible hairline. "
    "Remove highlights and all cast shadows, even inside the eye sockets, under the nose, jaw and chin. Soft even matte colour with detailed pores, natural local variations and no retouching. A plain teal t-shirt covers her shoulders."
)


def hybrid(view, write, source="nj", size=(1536, 2304), mode="lcm", portrait="qa"):
    angles = {
        "front": "Keep the exact front pose, with her head and both feet pointing straight forward.",
        "rightquarter": "The floor and her whole body have rotated by 45 degrees towards image right, front three-quarter view. The camera sees the front of her shirt, both kneecaps and part of the far cheek. She looks at an eye-level mark far outside the right edge of the frame. Her head and eyes turn with her chest and feet.",
        "lowright": "The camera is beneath a clear glass floor, looking steeply up at her from 45 degrees below the horizontal. Her whole body faces diagonally right, showing the front of her shirt. The soles of both feet are near the camera. We see under her chin and nose. She is staring straight ahead at the distant horizon to the right, high above the camera.",
        "right": "Her entire body faces right in an exact side profile. We see one ear and one eye. Both feet point right. Her gaze is level and straight ahead towards the right.",
    }
    text = " ".join(
        [
            "The adult woman of twenty-two in <Picture 1> is <Subject 1>. <Picture 2> shows the exact face of <Subject 1> in close-up.",
            "The target image is a single full-length colour photograph of <Subject 1> from head to toe.",
            angles[view],
            "Keep the exact proportions of <Picture 1>, its very full bust, narrow waist, rounded hips, strong legs, clothing, the angle of both arms and the distance between her bare feet. Keep her fitted opaque teal t-shirt and matching mid-thigh shorts.",
            "Give her the exact face from <Picture 2>, her soft full cheeks, green eyes, pink lips, tiny freckles and gentle closed smile. Her copper hair is in a loose bun.",
            "Full figure entirely within the frame, both feet and all fingers visible. Unretouched photograph with even soft ambient fill against a plain light grey studio background.",
        ]
    )
    return graph([source, portrait], write, text, size, mode)


def full(write,view="front",width=3072,mode="lcm",portrait="qa"):
    hero="nj" if view=="front" else "ni"
    direction="Her face is level and upright with direct eye contact." if view=="front" else "Keep the exact three-quarter angle. Her face and emerald green eyes point to the right of the frame just as in the original."
    prompt=" ".join([
        "The adult woman of twenty-two in <Picture 1> is <Subject 1>. <Picture 2> shows the same woman's face in close-up. The target image is a single head-to-toe portrait of <Subject 1> at the exact scale and position shown in <Picture 1>.",
        "Replace only the face with the exact facial features, skin colour and fine freckles from <Picture 2>.",
        direction,
        "Her full pink lips touch gently with just a hint of a smile, cheeks smooth and relaxed, the corners of her mouth at rest.",
        "Keep her copper hair tied in a bun. Keep the same generous bust, waist, hips, leg length, arm position, fingers, dark teal fitted opaque T-shirt and shorts, bare feet and room as in <Picture 1>.",
        "The entire figure, from the top of her bun to the soles of her feet, is in focus in a detailed unretouched photograph. Natural skin texture and individual small freckles."
    ])
    return graph([hero,portrait],write,prompt,[width,width*3//2],mode)


def controls(tag, write):
    if tag=="hero":
        return {"hd":full(write),"he":full(write,"rightquarter")}
    if tag == "hybrid":
        return {
            "ha": hybrid("front", write),
            "hb": hybrid("rightquarter", write),
            "hc": hybrid("lowright", write),
        }
    if tag == "clean":
        return {
            "md": graph(["qa"], write, SCAN, [2048, 2560]),
            "me": graph(["qa"], write, ALBEDO, [2048, 2560]),
            "mf": graph(["qa"], write, ALBEDO, [2048, 2560], "texture"),
        }
    raise ValueError(tag)


def compare(src, write, prefix="m"):
    size = read(ROOT / (src + ".receipt"))["size"]
    return {
        prefix + k: graph([src], write, EDIT[tag], size)
        for k, tag in (("a", "small"), ("b", "alopecia"), ("c", "even"))
    }
