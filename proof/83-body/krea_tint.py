"""Reproduce the exact 707 5B graph and vary only the requested attributes."""

from copy import deepcopy
from pathlib import Path
import json
import re
from hashlib import sha256

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / ".cache/krea83"
ROOT = BASE / "tint"
OLD = BASE / "fill"
PRIOR = "93cf8ad1e5487f15ef594935bc2bd29a2a586037fc2fa8c5e56dda057f761f27"
ORIGINAL = "5d76d287bd80d0150a29c2c3930f01d42ffd84fad5457acef8d5b8657cff4272"
GROUPS = ("pilots", "detail", "focus", "confirm", "copperbow", "finalbow")
LIMIT = 49 + 12 + 8


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def encode(g):
    return (
        json.dumps(g, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def read(p):
    return json.loads(p.read_bytes())


def original():
    p = OLD / "direct5b.json"
    pin = HERE / "krea-fill.json"
    if (
        digest(pin) != PRIOR
        or digest(p) != ORIGINAL
        or digest(OLD / "direct5b.png") != read(pin)["original"]
        or digest(OLD / "all-receipts.json") != read(pin)["receipts"]
    ):
        raise ValueError("Check 5B source and receipts")
    return read(p)


# All 17 comparisons share the same first step. The first version changes
# only the indicated words. The stronger options test colour salience.
HAIR = (
    "natural rich copper-red",
    "naturally vivid ginger-red",
    "deep reddish copper, flame-red in the daylight",
)
EYE = ("clear grass-green", "bright emerald green", "vivid spring-green")
LIP = (
    "slightly plumper rose-pink lips",
    "naturally plump rose-pink lips, a pillowy lower lip and a full upper lip",
    "fuller soft pink lips with a little more height through the centre",
)
EXCLUDE = " Brown hair, dull brown eyes, amber irises, hazel eyes, thin lips, lip liner, lipstick."


def words(text, part, features, grade):
    edits = []
    if "h" in features:
        edits.append(
            ("Natural auburn red hair", HAIR[grade].capitalize() + " hair")
            if part == "ciara"
            else ("tousled auburn hair", "tousled " + HAIR[grade] + " hair")
        )
    if "e" in features:
        if part == "ciara":
            edits.append(("electric green eyes", EYE[grade] + " eyes"))
        else:
            edits.extend(
                [
                    ("crisp green irises", "crisp " + EYE[grade] + " irises"),
                    ("soft light green eyes", EYE[grade] + " eyes"),
                ]
            )
    if "l" in features:
        edits.append(
            ("full lips" if part == "ciara" else "full rose-pink lips", LIP[grade])
        )
    for before, after in edits:
        if text.count(before) != 1:
            raise ValueError(before)
        text = text.replace(before, after)
    return text


def variant(
    base,
    features="hel",
    grade=0,
    start=5,
    last=1.45,
    middle=1.0,
    avoid=False,
    last_features=None,
):
    if start not in (1, 2, 3, 4, 5) or not 1 <= last <= 2.6 or not 1 <= middle <= 2.0:
        raise ValueError("Check guidance")
    g = deepcopy(base)
    final = g["positive"]["inputs"]
    final["text"] = words(
        final["text"],
        "positive",
        features if last_features is None else last_features,
        grade,
    )
    if avoid:
        g["negative"]["inputs"]["text"] += EXCLUDE
    g["sampler"]["inputs"]["cfg"] = last
    if start < 5:
        g["change"] = deepcopy(g["ciara"])
        g["change"]["inputs"]["text"] = words(
            g["change"]["inputs"]["text"], "ciara", features, grade
        )
        g["changezero"] = dict(
            class_type="ConditioningZeroOut", inputs=dict(conditioning=["change", 0])
        )
        if start > 1:
            g["prefix"] = deepcopy(g["continued"])
            g["prefix"]["inputs"]["end_at_step"] = start
        g["continued"]["inputs"].update(
            start_at_step=start,
            positive=["change", 0],
            negative=["changezero" if middle == 1 else "negative", 0],
            cfg=middle,
            latent_image=["prefix" if start > 1 else "early", 0],
        )
    return g


def initial():
    base = original()
    cases = {"control": base}
    for key, feature in [("red", "h"), ("green", "e"), ("fuller", "l")]:
        cases[key] = variant(base, feature, 1, 1)
    for i, stem in enumerate(("copper", "ginger", "flame")):
        for start in (5, 3, 1):
            cases[stem + str(start)] = variant(base, grade=i, start=start)
    for i, stem in enumerate(("copper", "ginger")):
        cases[stem + "push"] = variant(
            base, grade=i, start=3, middle=1.27, last=1.66, avoid=True
        )
        cases[stem + "mid"] = variant(base, grade=i, start=1, last_features="")
    if len(cases) != 17:
        raise ValueError("Pilot size")
    return cases


def validate(g):
    allowed = {
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "EmptyLatentImage",
        "CLIPTextEncode",
        "ConditioningZeroOut",
        "KSamplerAdvanced",
        "VAEDecode",
        "SaveImage",
        "SolidMask",
        "FeatherMask",
        "LatentCut",
        "LatentUpscale",
        "LatentCompositeMasked",
        "LatentBlend",
        "MaskComposite",
        "InvertMask",
    }
    if (
        g["base"]["inputs"]["unet_name"] != "krea2_turbo_fp8_scaled.safetensors"
        or g["clip"]["inputs"]["clip_name"] != "qwen3vl_4b_bf16.safetensors"
        or g["vae"]["inputs"]["vae_name"] != "wan_2.1_vae.safetensors"
        or g["latent"]
        != dict(
            class_type="EmptyLatentImage",
            inputs=dict(width=768, height=960, batch_size=1),
        )
        or g["decode"]["inputs"]["samples"]
        != ["finish" if "finish" in g else "sampler", 0]
        or g["sampler"]["inputs"]["end_at_step"] != 8
    ):
        raise ValueError("Check checkpoint or size")
    if "finish" in g and (
        g["finish"]["class_type"] != "LatentCompositeMasked"
        or g["finish"]["inputs"]["destination"] != ["sampler", 0]
        or g["fieldx"]["inputs"]["samples"] != ["sampler", 0]
    ):
        raise ValueError("Invalid local control")
    for node in g.values():
        k = node["class_type"]
        if k not in allowed:
            raise ValueError(k)
        if k == "KSamplerAdvanced":
            s = node["inputs"]
            if (
                s["noise_seed"] != 707
                or s["steps"] != 8
                or s["model"] != ["base", 0]
                or s["sampler_name"] != "euler"
                or s["scheduler"] != "simple"
                or s["add_noise"]
                != ("enable" if s["start_at_step"] == 0 else "disable")
            ):
                raise ValueError("Unexpected trajectory")


def exact(path, token, write):
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(token)
    if path.read_bytes() != token:
        raise ValueError("Changed " + path.name)


def stage(tag, cases, write=False, *, root=ROOT):
    if write:
        root.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, g in cases.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", name):
            raise ValueError(name)
        validate(g)
        g["save"]["inputs"]["filename_prefix"] = name
        p = root / (name + ".json")
        exact(p, encode(g), write)
        records[name] = dict(group=tag, graph=digest(p), inputs={})
    exact(root / (tag + ".json"), encode(records), write)
    return records


def planned(write=False):
    entries = stage("pilots", initial(), write)
    for tag in GROUPS[1:]:
        if (ROOT / (tag + ".json")).is_file():
            from krea_tint_detail import chosen

            more = stage(tag, chosen(tag))
            if entries.keys() & more.keys():
                raise ValueError("Repeated names")
            entries.update(more)
    if len(entries) > LIMIT:
        raise ValueError("Over limit")
    return entries


if __name__ == "__main__":
    print(" ".join(planned(True)))
