"""Resolve a user-approved whole asset from its exact original bytes, offline."""

import argparse
from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
BANK = HERE.parents[1] / ".cache/references82"
REGISTRY = HERE / "designs.json"


def approved(name, registry=REGISTRY, root=BANK):
    asset = json.loads(registry.read_bytes())["assets"].get(name)
    if not asset or asset.get("status") != "signed-off":
        raise ValueError(f"{name} needs user sign-off on a complete view")
    path = (root / asset["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"{name} design outside the local bank")
    data = path.read_bytes()
    if sha256(data).hexdigest() != asset["sha256"]:
        raise ValueError(
            f"Changed design for {name}. Restore {asset['sha256']} at {path}"
        )
    return asset, data


def review_image(cache, name, registry=REGISTRY):
    """Register one verified design without changing its lineup."""
    import io
    import bank
    import numpy as np
    from PIL import Image

    asset, raw = approved(name, registry)
    with Image.open(io.BytesIO(raw)) as im:
        w, h = im.size
        if asset.get("layout") == "four-view":
            from character_sheet import frames, VIEWS

            cache.blob(raw, "png")
            row = dict(
                name=name, role="signed-design", kind="body", size=[w, h],
                inputs=dict(files=dict(colour=asset["sha256"])),
                frames=frames(cache, im), views=list(VIEWS), stats={},
            )
            key = cache.blob(bank.encode(row), "json").split(".")[0]
            return asset, row, key
        top = np.asarray(im.crop((0, 0, w, h // 4)).convert("RGB"))
        face = bank.detect(top, [w // 4, 0, w // 2, h // 4]) or bank.detect(top)
        im.thumbnail((150, 150))
        thumb = bank.image(cache, np.asarray(im.convert("RGB")))
    frame = dict(
        images=dict(colour=cache.blob(raw, "png")),
        thumb=thumb,
        box=[0, 0, w, h],
        crop=[0, 0, w, h],
        face=face,
    )
    row = dict(
        name=name,
        role="signed-design",
        kind="body",
        size=[w, h],
        inputs=dict(files=dict(colour=asset["sha256"])),
        frames=dict(Front=frame),
        views=["Front"],
        stats={},
    )
    key = cache.blob(bank.encode(row), "json").split(".")[0]
    return asset, row, key


def publish(names):
    """Make the five signed human designs reviewable without any portrait files."""
    import bank

    cache = bank.Cache(BANK, False)
    gallery = []
    for name in names:
        asset, row, key = review_image(cache, name)
        w, h = row["size"]
        face = row["frames"]["Front"]["face"]
        gallery.append(
            dict(
                name=name,
                b=key,
                slot=row["role"],
                **{k: asset[k] for k in ("top", "sole", "cm", "outfit")},
            )
        )
        print(
            f"{name} {w} × {h}",
            "eye span",
            face["pupil"] if face else "unknown",
            "mouth",
            face["mouth"] if face else "unknown",
        )
        print(
            f"http://127.0.0.1:5204/references/?person={name}&a={key}&b={key}&region=Face&free=1&native=1"
        )
    stamp = cache.blob(bank.encode(gallery), "json").split(".")[0]
    with bank.updating(bank.REVIEW / "catalog.json") as index:
        for item in gallery:
            index.setdefault(item["name"], {})[item["slot"]] = dict(
                title="Signed design",
                key=item["b"],
                views=bank.read(bank.REVIEW / (item["b"] + ".json"))["views"],
                kind="body",
                lineup=stamp,
            )
    print(f"http://127.0.0.1:5204/references/?looks={stamp}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", nargs="?")
    cli.add_argument(
        "--publish", action="store_true", help="Reopen the development lineup locally"
    )
    args = cli.parse_args()
    if args.publish and not args.name:
        publish(("orla", "arun", "mara", "ivar", "ren"))
    elif args.name and not args.publish:
        asset, _ = approved(args.name)
        print(asset["sha256"], BANK / asset["path"])
    else:
        cli.error("Pass one asset ID or --publish")
