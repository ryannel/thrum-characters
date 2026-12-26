"""Raw 768 x 960 stock Turbo trials. Each graph starts with one draw from noise.

The split graph retains the intermediate noisy latent. It encodes no image
and never decodes between stages. Include both unsplit and split baselines.
"""

import json
import re
from krea_casting import PROMPT_O as O, U, build
from krea_portrait import node, HOME as FIRST

ROOT = FIRST / "raw-turn"
INPUT = ROOT / "inputs"
EVEN = O.replace(
    "soft window light", "flat even open shade, large white reflector in front of her"
)
FLASH = O.replace(
    "soft window light",
    "shadowless on-axis ring flash with strong white fill from both sides",
)
IRISH = (
    O.replace("redhead from Belfast", "Northern Irish redhead")
    .replace("large light green eyes", "almond-shaped green eyes")
    .replace(
        "Her face is nearly square to the camera.",
        "Her head tilts slightly towards the right of the photograph.",
    )
    .replace(
        "soft window light",
        "bright overcast light directly in front, almost shadowless",
    )
)
NATURAL = (
    O.replace("redhead from Belfast", "young woman from Northern Ireland")
    .replace("large light green eyes", "almond shaped bright green eyes")
    .replace("full pink lips", "full lips, a distinct Cupid's bow")
    .replace(
        "soft window light",
        "diffused window light from the right, with a large white bounce board on the left",
    )
)
BALD = (
    EVEN.replace("redhead from Belfast", "completely bald woman from Northern Ireland")
    .replace(
        "large light green eyes with long eyelashes, dark brown arched eyebrows",
        "almond shaped green eyes with bare pink eyelid margins, smooth bare brow ridges",
    )
    .replace("small pearl studs", "bare ears")
    .replace(
        "Her natural auburn hair is wavy and a bit messy.",
        "Her bare head is completely hairless, the pale freckled skin continues over the smooth skull. She wears a high neck cobalt blue T-shirt.",
    )
)
BARE = (
    "Photograph of a bald woman. Her whole head is bare, from forehead to crown. Completely bald. "
    "She has alopecia universalis, smooth skin across her brow and bare pink rims to her eyelids. "
    "A beautiful Northern Irish woman of twenty-two, curvy but fit. Light green eyes and hundreds of small freckles. "
    "A straight nose, full pink lips together and a dimple on one cheek. Head upright, eyes straight ahead. "
    "Cobalt blue crew-neck T-shirt. Shadowless fill light from a white tent on every side, neutral grey backdrop. Passport photograph."
)
HAIR = (
    "A woman with long dark brown hair pulled back in a bun, vivid dark eyebrows and long black eyelashes with mascara, "
    "dark hair along the top of her forehead, harsh side lighting and a dark shadow over one cheek."
)
UNEVEN = O.replace(
    "soft window light",
    "strong light coming in from the left with a dark shadow covering the right side of the face",
)
U_FLAT = U.replace(
    "soft bright window light from the right", "soft even daylight from straight ahead"
)
FLASH_SHAPE = FLASH.replace("large light green eyes", "almond shaped bright green eyes")
FLASH_COLOUR = (
    FLASH_SHAPE.replace(
        "bright green eyes", "yellow-green eyes with a dark green limbal ring"
    )
    .replace("full pink lips", "full rosy lips with a distinct Cupid's bow")
    .replace("redhead from Belfast", "Northern Irish redhead")
    .replace("a soft round face", "a soft oval face")
    .replace(
        "one cheek dimpling", "one corner of her lips lifting and a single cheek dimple"
    )
)
FLASH_BARE = (
    BARE.replace("a bald woman", "a woman with a shaved smooth freckled scalp")
    .replace("Light green eyes", "Almond shaped yellow-green eyes")
    .replace(
        "Shadowless fill light from a white tent on every side",
        "Shadowless on-axis ring flash with strong white fill from both sides",
    )
)
TEXTS = {
    "o": O,
    "e": EVEN,
    "f": FLASH,
    "i": IRISH,
    "n": NATURAL,
    "u": U,
    "v": U_FLAT,
    "b": BALD,
    "a": BARE,
    "shape": FLASH_SHAPE,
    "colour": FLASH_COLOUR,
    "bare": FLASH_BARE,
    "dummy": "A studio photograph of a bald store mannequin displaying a blue high neck T-shirt. Tight close-up of the smooth round bald head. Light flesh coloured resin with a gently rounded face, green eyes and closed pink lips. Neutral light grey background, flat light.",
    "actor": "A completely bald adult actor with an entirely bare smooth scalp, shaved smooth brow ridges, light green eyes, pale freckled skin, full lips together and a round face. Smoothly shaved chin, vivid blue crew-neck shirt. Directly facing the camera. Frontal flash, plain grey wall. Casting photograph.",
}


def advance(positive, negative, seed, begin, end, cfg):
    return node(
        "KSamplerAdvanced",
        model=["base", 0],
        positive=[positive, 0],
        negative=[negative, 0],
        add_noise="disable" if begin else "enable",
        noise_seed=seed,
        steps=8,
        cfg=cfg,
        sampler_name="euler",
        scheduler="simple",
        latent_image=["early" if begin else "latent", 0],
        start_at_step=begin,
        end_at_step=end,
        return_with_leftover_noise="enable" if end < 8 else "disable",
    )


def trial(key, seed=606, *, first="o", step=0, avoid="", cfg=1.0):
    if not 0 <= step < 8 or not 1 <= cfg <= 2.6 or bool(avoid) != (cfg > 1):
        raise ValueError("Check conditioning")
    graph = build(TEXTS[key], seed)
    if avoid:
        graph["negative"] = node("CLIPTextEncode", clip=["clip", 0], text=avoid)
        graph["sampler"]["inputs"]["cfg"] = cfg
    if step:
        graph["initial"] = node("CLIPTextEncode", clip=["clip", 0], text=TEXTS[first])
        graph["zero"] = node("ConditioningZeroOut", conditioning=["initial", 0])
        graph["early"] = advance("initial", "zero", seed, 0, step, 1.0)
        graph["sampler"] = advance("positive", "negative", seed, step, 8, cfg)
    return graph


def switches():
    # Keep both the same-text split and an unsplit control. Cache hits in a
    # shared prefix are recorded separately from execution of the last stage.
    graphs = {"equal": trial("o"), "split": trial("o", step=3)}
    for k in ("e", "f", "i", "n"):
        graphs["text" + k] = trial(k)
        graphs["late" + k] = trial(k, step=3)
    for k in ("e", "i"):
        graphs["first" + k] = trial(k, step=1)
        graphs["last" + k] = trial(k, step=5)
    graphs["uopen"] = trial("v", 707)
    graphs["ulate"] = trial("v", 707, first="u", step=3)
    graphs["fill"] = trial("e", step=2, avoid=UNEVEN, cfg=1.5)
    graphs["balance"] = trial("f", step=2, avoid=UNEVEN, cfg=1.6)
    return graphs


def hair():
    graphs = {}
    for k in ("b", "a"):
        for j, cfg in enumerate((1.0, 1.5, 2.1)):
            graphs["cue" + k + str(j)] = trial(k, avoid=HAIR if j else "", cfg=cfg)
        graphs["start" + k] = trial(k, step=2, avoid=HAIR, cfg=1.7)
        graphs["carry" + k] = trial(k, first=k, step=3, avoid=HAIR, cfg=1.7)
    return graphs


def flash_trials():
    group = {"pure" + key: trial(key) for key in ("shape", "colour")}
    for key in ("i", "colour"):
        for i in (1, 2, 3, 4):
            group["iris" + key + str(i)] = trial(key, first="f", step=i)
    return group


def silhouette_trials():
    return {
        "outline" + key + str(i): trial("bare", first=key, step=i)
        for key in ("dummy", "actor")
        for i in (1, 2, 3)
    }


def save(name, graph):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError(name)
    graph["save"]["inputs"]["filename_prefix"] = name
    data = (json.dumps(graph, indent=2) + "\n").encode()
    file = ROOT / (name + ".json")
    if file.exists():
        if file.read_bytes() != data:
            raise ValueError("Plan changed " + name)
    else:
        with file.open("xb") as f:
            f.write(data)
    return name


def plan():
    INPUT.mkdir(exist_ok=True, parents=True)
    for group in (switches(), hair()):
        print(" ".join(save(n, g) for n, g in group.items()))


if __name__ == "__main__":
    plan()
