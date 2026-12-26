"""Rebuild the dark bob controls and change the single hair sentence, offline.

The original hair sweep and the i19g seed search used another checkpoint.
This ports their text and settings to vanilla Turbo. No guide or LoRA.
"""

from copy import deepcopy
from hashlib import sha1
import json
from statistics import median
from zipfile import ZipFile, ZipInfo
from krea_portrait import H, a8_text, BF, WAN, read, write, digest, histories
from krea_compare import measure, bank, HOME, TARGET, distance
from krea_review import URL
from krea_validation import OUT

PIN = {
    "hs-front-09": "2c4a342523b8bcceaeef6a39e1a3af27652e7a131bfeba720267f18dbd0fd6ae",
    "hair-var-01": "b9ffe3cccb9a1f0587fb8140f9954572a4d971a6362fb30b0ac694276205a949",
    "dataset-v2-plan.p1": "f3e478471c8865a755be394abfb8c8a01ef609f2daf865f8d0fefca51bed7c3d",
}


def auburn():
    prompt = a8_text()
    return prompt[prompt.index("Natural auburn") : prompt.index(" She is smiling")]


def source(stem):
    p = H / (stem + ".json")
    if digest(p) != PIN[stem]:
        raise ValueError(stem)
    return json.loads(p.read_bytes())


def original(stem, seed):
    p = source(stem)
    v, f = p["variants"][0], p["framings"][0]
    if v["strength"] or (f["w"], f["h"]) != (1024, 1280) or p["vae"] != WAN:
        raise ValueError(stem)
    graph = read("labshort")
    if graph["clip"]["inputs"]["clip_name"] != BF:
        raise ValueError("Check text encoder")
    # Keep both spaces before the tail as in the original bodysweep script.
    prompt = " ".join((f["lead"], v["text"], f["tail"]))
    if stem.startswith("dataset") and (
        f["id"] != "H_front" or len(prompt.split()) != 249
    ):
        raise ValueError("Check catalogue recipe")
    graph["positive"]["inputs"]["text"] = prompt
    graph["sampler"]["inputs"]["seed"] = seed
    return graph


def exchange(g, replacement=None):
    if replacement is None:
        replacement = auburn()
    bob = source("hair-var-01")["variants"][0]["attrs"]["hair"]
    result = deepcopy(g)
    node = result["positive"]["inputs"]
    if node["text"].count(bob) != 1 or node["text"].count(replacement):
        raise ValueError("Ambiguous hair instruction")
    node["text"] = node["text"].replace(bob, replacement)
    return result


def historical():
    """Port F_hero, F_front and the later hi-res training H_front to vanilla."""
    for tag, blob, frame, seed, steps in (
        ("hero", "969ea546c635820862801de6524104c7748b0567", "F_hero", 707, 8),
        ("first", "969ea546c635820862801de6524104c7748b0567", "F_front", 71658, 8),
        ("native", "8e6b98dfa0d3f3a1d5950cd5e0835faa2f30bb07", "H_front", 707, 12),
    ):
        content = (H / "dataset-check" / blob).read_bytes()
        if sha1(b"blob %d\0" % len(content) + content).hexdigest() != blob:
            raise ValueError("Check historical head recipe")
        doc = json.loads(content)
        (f,) = [item for item in doc["framings"] if item["id"] == frame]
        (v,) = doc["variants"]
        g = read("labshort")
        args = g["sampler"]["inputs"]
        if (
            v["strength"]
            or doc["vae"] != WAN
            or f["seed"] != seed
            or v.get("steps", args["steps"]) != steps
            or v.get("cfg", 1) != 1
            or v.get("negative")
        ):
            raise ValueError("Check historical sampler")
        g["positive"]["inputs"]["text"] = " ".join((f["lead"], v["text"], f["tail"]))
        g["latent"]["inputs"].update(width=f["w"], height=f["h"])
        args.update(steps=steps, seed=seed)
        yield tag + "bob" + str(seed), g
        yield tag + "red" + str(seed), exchange(g)


def trials():
    histories()
    result = {}
    for family, stem, seeds in [
        ("canon", "dataset-v2-plan.p1", (707, 42, 7, 1234)),
        ("green", "hs-front-09", (707, 42204, 101, 202, 303, 404, 505, 606)),
        ("hair", "hair-var-01", (707,)),
    ]:
        for seed in seeds:
            g = original(stem, seed)
            result[family + "bob" + str(seed)] = g
            result[family + "red" + str(seed)] = exchange(g)
    hair = source("hair-var-01")
    for idx, token in [(3, "redbob"), (2, "copper"), (6, "bare")]:
        v = hair["variants"][idx]
        g = exchange(result["hairbob707"], v["attrs"]["hair"])
        if v["text"] not in g["positive"]["inputs"]["text"]:
            raise ValueError("More than the hair changed")
        result["hair" + token + "707"] = g
    for variant in ["round", "heart", "oval", "long", "square", "diamond"]:
        result["swap" + variant] = exchange(read("lab" + variant))
    result.update(historical())
    return result


def plan():
    for name, g in trials().items():
        write(name, g)
    print(" ".join(trials()))


def controls():
    planned = trials()
    return [
        (n, n.replace("bob", "red")) for n in planned if "bob" in n and "red" not in n
    ] + [("lab" + n[4:], n) for n in planned if n.startswith("swap")]


def inspect(names):
    proposed = trials()
    data = measure(names)
    for n, r in data.items():
        g = read(n)
        if (
            r["inputs"]
            or r["samplerCached"]
            or any("lora" in p["class_type"].lower() for p in g.values())
        ):
            raise ValueError("Check unassisted portrait " + n)
        if g["base"]["inputs"]["unet_name"] != "krea2_turbo_fp8_scaled.safetensors":
            raise ValueError(n)
        if n in proposed and {k: v for k, v in g.items() if k != "save"} != {
            k: v for k, v in proposed[n].items() if k != "save"
        }:
            raise ValueError("Graph changed " + n)
    return data


NOTE = """Ciara • Changing a single hair sentence on vanilla Krea 2 Turbo

The PNG in target/ is used for evaluation only. Each other portrait was
sampled from noise on the stock FP8 checkpoint, with BF16 text, Euler
and simple schedule, CFG 1. Most use 8 steps. The native pair uses 12.
No image, identity or pose conditioning.
The graph for each PNG includes its full positive text and seed.

The pairs in scores.json preserve every setting and the complete wording
outside the hair sentence. The six lab profiles use the original stock
Turbo and Qwen image VAE recipe. The green group uses i19g from hs-front-09.
Canon uses the 249-word H_front from dataset-v2-plan.p1. Hair uses the
head-and-shoulders framing in hair-var-01. These three groups use Wan 2.1
decode on stock Turbo. Hair has three extra ablations, long copper,
auburn bob and shaved. Each is a verbatim hair-var-01 variant.
First and hero come from the early shot list, neutral with eye makeup and
plain respectively. Native is the 2048 by 2560 version of H_front from
training set v3. Each is a Turbo port with the recorded settings except
for the model change. The captions do not appear in the positive text.

Distances measure 25 frontal landmarks in units of pupil separation
after centring, rotating and scaling. They cannot establish identity.
The independent photos are intended for visual review. Shadows, lashes
and expression are part of these originals. They are unsuitable as
shadow-free colour maps.
"""


def review():
    pairs = controls()
    current = list(dict.fromkeys([n for n, _ in pairs] + list(trials())))
    rows = inspect(current)
    if len({r["photo"] for r in rows.values()}) != len(rows):
        raise ValueError("Repeated samples")
    checks = []
    for a, b in pairs:
        g = exchange(read(a))
        g["save"]["inputs"]["filename_prefix"] = b
        if read(b) != g:
            raise ValueError("Paired graphs differ outside the hair sentence")
        x, y = rows[a], rows[b]
        checks.append(
            dict(
                bob=a,
                auburn=b,
                seed=g["sampler"]["inputs"]["seed"],
                before=x["distance"],
                after=y["distance"],
                between=distance(x["face"], y["face"]),
                url=URL + x["key"] + "&b=" + y["key"] + "&region=Face",
            )
        )
    checks.sort(key=lambda c: c["after"])
    nums = {
        k: round(median(c[k] for c in checks), 5)
        for k in ("before", "after", "between")
    }
    scores = dict(
        target=digest(TARGET),
        paired=checks,
        median=nums,
        images=rows,
        sourceHashes=PIN,
        hair=auburn(),
    )
    (OUT / "bob.json").write_bytes(bank.encode(scores))
    path = HOME / "Ciara-bob-to-auburn.zip"
    with ZipFile(path, "w") as archive:

        def add(key, payload):
            archive.writestr(ZipInfo(key), payload)

        add("README.txt", NOTE.encode())
        add("scores.json", bank.encode(scores))
        add("target/A8.png", TARGET.read_bytes())
        for n in current:
            for ext, folder in [(".png", "photos"), (".json", "workflows")]:
                add(folder + "/" + n + ext, (HOME / (n + ext)).read_bytes())
            add(
                "prompts/" + n + ".txt",
                (read(n)["positive"]["inputs"]["text"] + "\n").encode(),
            )
    with ZipFile(path) as a:
        if len(set(a.namelist())) != 3 * len(current) + 3 or a.testzip() is not None:
            raise ValueError("Check portrait archive")
    print(nums, checks[0]["auburn"], digest(path))
    return scores


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--review", action="store_true")
    if parser.parse_args().review:
        review()
    else:
        plan()
