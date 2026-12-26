"""Stock 707 timing controls and one fixed camera compensation study."""

from copy import deepcopy

from krea_ciara import a8_text
from krea_copper import N
from krea_fill import PREV, ROOT, INPUT, fname
from krea_camera import CAMERAS
from krea_latent import condition
from krea_latent_detail import archive_wording
from krea_latent_run import inputs
from krea_review import digest, bank
from krea_switch import advance, node

PILOTS = ("front", "lowleft", "lowright", "right")
# Match gain at two denoising strengths, then test the lighting instruction.
SETTINGS = {
    "unchanged": (0.0, 0.595, False),
    "medium": (0.65, 0.595, False),
    "full": (1.20, 0.595, False),
    "softzero": (0.0, 0.47, False),
    "softmedium": (0.65, 0.47, False),
    "softfull": (1.20, 0.47, False),
    "dome": (0.65, 0.47, True),
    "diffuse": (0.0, 0.535, True),
}
TURNS = ("fillfirst", "fillsecond")
COUNTS = {"looks": 25, "pilots": 32, "turns": 20}
STYLE = (
    "A close unretouched photograph of a beautiful freckled adult Northern Irish woman with a fit curvy build. "
    "She looks into the camera with soft light green eyes and a gentle closed smile. Her left cheek dimples. "
    "Small straight nose with a rounded tip, soft tapered chin, full rose-pink lips with a pronounced Cupid's bow. "
    "Dark feathery arched brows, long lashes, tousled auburn hair, a pearl stud. "
    "Bright window daylight, warm pale wall, handheld portrait on fine grain colour negative film, sharp focus."
)
SKIN = (
    "Tiny cinnamon-brown freckles are individually visible on her pale forehead, across the bridge of her nose and on both rosy cheeks. "
    "Fine dry skin texture, visible pores, naturally glossy lower lip, separate individual lashes, crisp green irises with fine radial fibres."
)
NEG = "Soft focus, retouched beauty campaign, porcelain skin, heavy foundation, plastic skin, painted freckles, smooth CGI, blurred eyebrows, airbrushed portrait."


def timing():
    text = a8_text()
    original = archive_wording(text)["archive"][N]
    saved = bank.read(PREV / (N + ".json"))
    original["save"]["inputs"]["filename_prefix"] = N
    if original != saved:
        raise ValueError("Check seed-707 reference graph")
    # Keep the first two stages exactly the same. Vary only the last
    # description, change point and guidance at that final stage.
    more = (
        text.replace(
            "A light dusting of fine natural freckles across her nose and cheeks, softly blended into the skin.",
            SKIN,
        )
        .replace("large electric green eyes", "almond-shaped luminous green eyes")
        .replace(
            "clear and even with no moles or dark spots, completely unretouched.",
            "freckles clearly visible, completely unretouched.",
        )
    )
    if SKIN not in more:
        raise ValueError("Check archive text")
    options = {
        "powder": more,
        "direct": SKIN + " " + STYLE,
        "camera": STYLE + " " + SKIN,
        "colour": more.replace("a straight nose", "a small slim straight nose")
        .replace(
            "the camera at her eye height",
            "light reflected from a white wall under her chin, the camera at her eye height",
        )
        .replace(
            "Shot on a Canon EOS R5 with an 85mm f/1.4 lens on Kodak Portra 400, distinct film grain texture, unretouched.",
            "Fine-grain 35mm colour portrait. Pin-sharp eyes and natural skin microtexture.",
        ),
    }
    graphs = {"repeatportrait": original}
    for stop in (3, 5, 6):
        for label, finish in options.items():
            for strength in (1.0, 1.45):
                g = deepcopy(original)
                condition(g, "ciara", text)
                g["positive"]["inputs"]["text"] = finish
                if strength > 1:
                    g["negative"] = node("CLIPTextEncode", clip=["clip", 0], text=NEG)
                g["continued"] = advance("ciara", "ciarazero", 707, 1, stop, 1)
                g["sampler"] = advance("positive", "negative", 707, stop, 8, strength)
                g["sampler"]["inputs"]["latent_image"] = ["continued", 0]
                graphs[label + str(stop) + ("b" if strength > 1 else "a")] = g
    for g in graphs.values():
        if inputs(g, "wording"):
            raise ValueError("Unexpected input")
    return graphs


def camera(view, setting, *, outer=False):
    source = "lockone" + view
    p = PREV / (source + ".json")
    if digest(p) != bank.read(PREV / "all-receipts.json")[source]["graph"]:
        raise ValueError(source)
    g = bank.read(p)
    gain, strength, words = SETTINGS[setting]
    g["source"]["inputs"]["image"] = "studyfillanchor.png"
    g["start"]["inputs"]["image"] = fname(view, "start", gain)
    g["block"]["inputs"]["image"] = fname(view, "outer" if outer else "edit")
    g["guide"]["inputs"]["image"] = fname(view, "guide")
    g["sampler"]["inputs"]["denoise"] = strength
    if words:
        d = g["positive"]["inputs"]
        d["prompt"] = d["prompt"].split("Photographic skin detail.")[0] + (
            "Clinical colour photograph in a white light sphere. The camera records diffuse skin colour. "
            "Flat high key illumination on all sides at once, the underside of the chin and the temples as bright as the forehead. "
            "Scattered individual light freckles across the bare crown, plain grey backdrop."
        )
    return g


def graphs(group):
    if group == "looks":
        return {"words": timing()}
    if group == "pilots":
        return {k: {k + v: camera(v, k) for v in PILOTS} for k in SETTINGS}
    if group != "turns":
        raise ValueError("Unknown group")
    choice = bank.read(ROOT / "chosen.json")["setting"]
    return {k: {k + v: camera(v, choice, outer=True) for v in CAMERAS} for k in TURNS}


def plan(group, save=False):
    index = {}
    for label, items in graphs(group).items():
        for n, g in items.items():
            g["save"]["inputs"]["filename_prefix"] = n
            p = ROOT / (n + ".json")
            if save and not p.exists():
                with p.open("xb") as f:
                    f.write(bank.encode(g))
            if bank.read(p) != g:
                raise ValueError("Changed graph " + n)
            images = {}
            for item in g.values():
                if item["class_type"].startswith("LoadImage"):
                    img = item["inputs"]["image"]
                    if not img.startswith("studyfill") or "/" in img:
                        raise ValueError(img)
                    images[img] = digest(INPUT / img)
            if bool(images) == (group == "looks"):
                raise ValueError("Image input mismatch")
            index[n] = dict(group=label, graph=digest(p), inputs=images)
    if len(index) != COUNTS[group]:
        raise ValueError("Unexpected count")
    q = ROOT / (group + ".json")
    if save and not q.exists():
        with q.open("xb") as f:
            f.write(bank.encode(index))
    if bank.read(q) != index:
        raise ValueError("Changed queue")
    return index


def choose(setting):
    if setting not in SETTINGS:
        raise ValueError(setting)
    p = ROOT / "chosen.json"
    if not p.exists():
        with p.open("xb") as f:
            f.write(bank.encode(dict(setting=setting, edge="outer")))
    if bank.read(p) != dict(setting=setting, edge="outer"):
        raise ValueError("Prior selection exists")
    return plan("turns", True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 2:
        print(" ".join(choose(sys.argv[1])))
    else:
        for group in ("looks", "pilots"):
            print(" ".join(plan(group, True)))
