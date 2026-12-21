"""Restore the two captured H3 images and identity guide to the review bank offline."""
import sys
import numpy as np
from PIL import Image

import h3
sys.path.insert(0, str(h3.HERE.parent / "82-references"))
import bank

ROOT = bank.ROOT / ".cache/body83/h3"
TITLES = {"guide": "Ciara · supplied portrait", "description": "H3 · A · written face",
          "portrait": "H3 · B · portrait guide"}
URL = "http://127.0.0.1:5204/references/?person=orla"


def row(cache, variant, record):
    guide = variant == "guide"
    base = ROOT / variant
    image = ROOT / "portrait.png" if guide else base / "image.png"
    sha = h3.digest(image)
    if sha != (h3.PORTRAIT if guide else record["sha256"]):
        raise ValueError(f"Restore the pinned private {variant} original")
    info = dict(files={"colour": sha})
    if not guide:
        receipt = bank.read(base / "receipt.json")
        graph = base / "graph.json"
        if (receipt["variant"] != variant or receipt["sha256"] != sha
                or receipt["design"] != h3.DESIGN or receipt["seed"] != h3.SEED
                or receipt["modelLock"] != h3.digest(h3.HERE / "h3-models.json")
                or receipt["graph"] != record["graph"] or h3.digest(graph) != record["graph"]):
            raise ValueError(f"Check {variant} receipt or graph")
        expected = {"body.png": h3.digest(ROOT / "body.png")}
        if variant == "portrait":
            expected["portrait.png"] = h3.PORTRAIT
        if receipt["inputs"] != expected:
            raise ValueError("Check guide order and hashes")
        nodes = bank.read(graph)
        cond, = [v["inputs"] for v in nodes.values() if v["class_type"] == "MiniMaxH3ImageConditioning"]
        slots = {k: nodes[v[0]]["inputs"]["image"] for k, v in cond.items() if k.startswith("images.")}
        if (slots != {f"images.image_{i}": name for i, name in enumerate(expected, 1)}
                or cond["prompt"] != h3.prompt(variant)
                or (cond["width"], cond["height"]) != h3.SIZE or "vae" not in cond):
            raise ValueError("Submitted graph no longer matches the recorded comparison")
        info.update(design=h3.DESIGN, graph=record["graph"], seed=h3.SEED, guides=expected,
                    prompt=cond["prompt"], seconds=receipt["seconds"])
    with Image.open(image) as im:
        w, h = im.size
        if not guide and im.size != h3.SIZE:
            raise ValueError("Unexpected frame size")
        im.thumbnail((150, 150))
        thumb = bank.image(cache, np.asarray(im.convert("RGB")))
    frame = dict(images=dict(colour=cache.blob(image.read_bytes(), "png")), thumb=thumb,
                 box=record["box"], crop=[0, 0, w, h], focusEyes=record["eyes"])
    data = dict(name="orla", role="h3-"+variant, kind="face" if guide else "body",
                frames={"Front": frame}, size=[w, h], inputs=info, stats={}, views=["Front"],
                h3=variant)
    key = cache.blob(bank.encode(data), "json").split(".")[0]
    return dict(title=TITLES[variant], key=key, views=["Front"], kind=data["kind"])


def publish():
    records = bank.read(h3.HERE / "h3-review.json")
    cache = bank.Cache(bank.BANK, False)
    items = {v: row(cache, v, records[v]) for v in TITLES}
    with bank.updating(bank.REVIEW / "catalog.json") as catalog:
        for name, item in items.items():
            catalog["orla"]["h3-" + name] = item
    for left, right in [("description", "portrait"), ("guide", "portrait"), ("guide", "description")]:
        print(URL + "&a=" + items[left]["key"] + "&b=" + items[right]["key"] + "&region=Face")


if __name__ == "__main__":
    publish()
