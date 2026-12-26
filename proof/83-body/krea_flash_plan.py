"""Build matched 768 px Krea camera trials after checking the raw portrait."""

import sys
from krea_seed_plan import frame
from krea_camera import CAMERAS
from krea_flash_guide import key, INPUT, VIEWS, make
from krea_latent_run import freeze, check
from krea_latent_review import path
from krea_seed_review import reception
from krea_review import digest, bank
from krea_portrait import node
from krea_latent_run import ROOT
from krea_copper import N as COPPER


def anchor(n):
    r = check()[n]
    if r["inputs"] or not n.isalnum():
        raise ValueError("Choose only text-generated anchors")
    source = path(n)
    verify = reception(n, r, directory=ROOT)
    dest = INPUT / ("studytrajectoryraw" + n + ".png")
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(source.read_bytes())
    if digest(dest) != verify["photo"]:
        raise ValueError("Changed anchor")
    return dest.name


def pose(v, denoise, gate, amount=0.82, identity=None):
    if v not in CAMERAS or amount not in (
        0.5,
        0.82,
        0.34,
        0.67,
        0.61,
        0.62,
        0.63,
        0.64,
        0.71,
        0.72,
        0.73,
    ):
        raise ValueError(v)
    g = frame(v, True, "fit", "pose", denoise)
    for k in ("guide", "start"):
        g[k]["inputs"]["image"] = key(v, k, amount)
    g["source"]["inputs"]["image"] = (
        anchor(identity) if identity else key("front", "start", amount)
    )
    text = g["positive"]["inputs"]["prompt"]
    text = text.replace(
        "fine freckles continuing across a bare scalp",
        "delicate fine freckles scattering across her cheeks and temples and thinning out gradually over a smooth bare scalp",
    )
    text = text.replace(
        "Shadowless frontal flash under a white diffusion dome.",
        "Photographic skin detail. Shadowless frontal flash under a white diffusion dome. Strong fill from below.",
    )
    g["positive"]["inputs"]["prompt"] = text
    if amount == 0.73:
        if identity != "lid63b":
            raise ValueError("Check hairless conditioning source")
        # Keep the 606 camera controls, changing only the start and nose mask.
        # The 707 portrait contributes to the projected start alone.
    if amount in (0.71, 0.72):
        if identity not in (COPPER, None):
            raise ValueError("Keep the 707 identity separate")
        g["sampler"]["inputs"]["seed"] = 707
        g["positive"]["inputs"]["prompt"] = (
            text.replace(
                "Same completely bald 22-year-old Northern Irish woman",
                "Same beautiful 22-year-old Northern Irish woman with a completely hairless scalp and neck, total alopecia universalis",
            )
            .replace(
                "Green eyes, full lips together in a faint smile.",
                "Light electric green eyes, full pink lips together and a dimple on one cheek.",
            )
            .replace(
                "Photographic skin detail.", "Unretouched 100mm clinical photograph."
            )
        )
    if gate:
        g["block"] = node("LoadImageMask", image=key(v, "edit", amount), channel="red")
        g["protect"] = node(
            "SetLatentNoiseMask", samples=["latent", 0], mask=["block", 0]
        )
        g["sampler"]["inputs"]["latent_image"] = ["protect", 0]
    return g


def choices(photo):
    if photo == "lid63b":
        return {
            "grain": (0.47, True, 0.61, photo),
            "grainlow": (0.385, True, 0.61, photo),
            "grainmid": (0.52, True, 0.61, photo),
            "grainhigh": (0.595, True, 0.61, photo),
        }
    if photo != "clinic4":
        raise ValueError(photo)
    return {
        "bald": (0.47, True, 0.67, photo),
        "plain": (0.47, False, 0.67, photo),
        "spare": (0.36, True, 0.34, photo),
        "high": (0.595, True, 0.67, photo),
        "flat": (0.47, True, 0.34, photo),
        "open": (0.47, True, 0.67, None),
        "real": (0.47, True, 0.67, "lookcolour606"),
        "mild": (0.385, True, 0.82, photo),
        "lid": (0.47, True, 0.50, photo),
    }


def pilots(photo):
    return {
        prefix: {prefix + v: pose(v, *args) for v in VIEWS}
        for prefix, args in choices(photo).items()
    }


def selected(photo, keyname):
    if keyname == "soft" and photo == "lid63b":
        return (0.595, True, 0.62, photo)
    return choices(photo)[keyname]


def build(photo, keyname):
    params = selected(photo, keyname)
    for v in CAMERAS:
        make(v, params[2])
    return {
        run: {run + v: pose(v, *params) for v in CAMERAS}
        for run in ("photone", "phottwo")
    }


EXTRA = {
    "tone": (0.595, True, 0.63, "lid63b"),
    "lockone": (0.595, True, 0.64, "lid63b"),
    "locktwo": (0.595, True, 0.64, "lid63b"),
}

CUES = {
    "cueref": (0.595, True, 0.71, COPPER),
    "cuepose": (0.595, True, 0.71, None),
    "cuegentle": (0.47, True, 0.71, None),
}
TURNS = ("redone", "redtwo")


def last_controls(pilot):
    if pilot == "hybrid":
        return (0.595, True, 0.73, "lid63b")
    d, g, _, who = CUES[pilot]
    return (d, g, 0.72, who)


def copper(pilot=None, rebuild=False):
    if rebuild:
        for v in CAMERAS:
            make(v, 0.71 if pilot is None else last_controls(pilot)[2])
    if pilot == "hybrid":
        for v in CAMERAS:
            if digest(INPUT / key(v, "guide", 0.73)) != digest(
                INPUT / key(v, "guide", 0.64)
            ):
                raise ValueError("Keep the fixed camera")
    elif pilot is not None:
        for v in CAMERAS:
            for role in ("start", "projected", "guide"):
                if digest(INPUT / key(v, role, 0.71)) != digest(
                    INPUT / key(v, role, 0.72)
                ):
                    raise ValueError("Check isolated nostril change")
    params = CUES if pilot is None else {g: last_controls(pilot) for g in TURNS}
    return {
        name: {name + v: pose(v, *p) for v in (VIEWS if pilot is None else CAMERAS)}
        for name, p in params.items()
    }


def apertures(rebuild=False):
    groups = {}
    for name, p in EXTRA.items():
        angles = VIEWS if name == "tone" else CAMERAS
        if rebuild and name != "locktwo":
            for v in angles:
                make(v, p[2])
        groups[name] = {name + v: pose(v, *p) for v in angles}
    for v in VIEWS:
        for role in ("start", "projected", "guide"):
            if digest(INPUT / key(v, role, 0.63)) != digest(INPUT / key(v, role, 0.64)):
                raise ValueError("Check isolated facial control")
    return groups


def settings(name, s):
    p = ROOT / (name + ".json")
    if not p.exists():
        with p.open("xb") as f:
            f.write(bank.encode(s))
    if bank.read(p) != s:
        raise ValueError("Fixed decision")


if __name__ == "__main__":

    def pick(n):
        trial = "continuity" if n == "lid63b" else "portrait"
        settings("extra" if trial == "continuity" else "choice", dict(anchor=n))
        return trial

    if sys.argv[1:] == ["copper"]:
        freeze("copper", copper(rebuild=True))
    elif len(sys.argv) == 3 and sys.argv[1] == "copper":
        name = sys.argv[2]
        groups = copper(name)
        settings("redchoice", dict(source=COPPER, pilot=name))
        freeze("copperturn", groups)
    elif sys.argv[1:] == ["apertures"]:
        freeze("apertures", apertures(True))
    elif len(sys.argv) == 2:
        n = sys.argv[1]
        groups = pilots(n)
        freeze(pick(n), groups)
    elif len(sys.argv) == 3:
        n, k = sys.argv[1:]
        pick(n)
        groups = build(n, k)
        settings("final", dict(anchor=n, pilot=k))
        freeze("turn", groups)
    else:
        raise ValueError("Specify a checked anchor")
