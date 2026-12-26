"""Content-addressed views of the private, registered Krea front. Offline only."""

from krea_full import HOME, OUT, digest, bank, Image
from krea_review import publish, URL
from krea_surface import validate


FOCUS = {
    "Hand": [658, 3460, 1320],
    "Other hand": [4970, 3460, 1320],
    "Feet": [2816, 7870, 2260],
}


def build():
    fields, box = validate()
    views = {}
    keys = {}
    for key in ["shapeview", "flatview", "skincolour"]:
        row = bank.read(HOME / (key + ".review"))
        row["focus"] = FOCUS
        if row["photo"] != digest(HOME / (key + ".png")):
            raise ValueError(key)
        views[key] = row
        keys[key] = publish(key, {"Front": key}, views)
    if views["shapeview"]["photo"] != fields["image"]:
        raise ValueError("Check fields and source")
    face = views["shapeview"]["face"]
    a, b, c, d = box
    ratio = 768 / (c - a)
    eyes = [(face["eyes"][0] - a) * ratio, (face["eyes"][1] - b) * ratio]
    ruler = dict(eyes=eyes, pupil=ratio * face["pupil"], mouth=ratio * face["mouth"])
    for kind in ("relief", "normal"):
        for key in ("raw", "limited"):
            name = kind + "-" + key
            src = OUT / (name + ".png")
            with Image.open(src) as original:
                if original.size != (768, 1024):
                    raise ValueError(src)
                original.convert("RGB").save(HOME / (name + ".png"))
            views[name] = dict(face=ruler, size=[768, 1024])
            keys[name] = publish(name, {"Front": name}, views)
    for name in ("eligible", "traced"):
        (HOME / (name + ".png")).write_bytes((OUT / (name + ".png")).read_bytes())
        views[name] = dict(face=face, size=[5632, 8448], focus=FOCUS)
        keys[name] = publish(name, {"Front": name}, views)
    previous = bank.read(HOME / "results.json")["keys"]
    keys.update({k: previous[k] for k in ("refined", "h3", "target")})
    cases = [
        ("target", "flatview", "Face"),
        ("h3", "flatview", "Face"),
        ("shapeview", "skincolour", "Face"),
        ("relief-raw", "relief-limited", "Face"),
        ("normal-raw", "normal-limited", "Face"),
        ("shapeview", "flatview", "Hand"),
        ("shapeview", "flatview", "Other hand"),
        ("shapeview", "flatview", "Feet"),
        ("skincolour", "eligible", "Fit"),
        ("flatview", "traced", "Hand"),
    ]
    urls = [
        URL + keys[a] + "&b=" + keys[b] + "&region=" + r.replace(" ", "+")
        for a, b, r in cases
    ]
    (OUT / "viewer.json").write_bytes(bank.encode(dict(keys=keys, urls=urls)))
    return keys


if __name__ == "__main__":
    print(build()["flatview"])
