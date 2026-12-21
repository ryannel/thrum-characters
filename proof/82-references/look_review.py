"""Reopen one clothed design beside the original portrait. Offline, no matte."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image

import bank
import character_look
from measure import distance
from ledger import price


def review(brief):
    name, role = brief["subject"], brief["slot"]
    character_look.portrait(brief)
    folder = bank.BANK / "inputs" / name / role / "first"
    data = bank.read(folder / "submission.json")
    outcome = bank.read(folder / "outcome.json")
    path = folder / "image.png"
    if "archive" in brief:
        # Keep the original request private. The public description is editable.
        if brief["archive"] != dict(
            submission=bank.filehash(folder / "submission.json"),
            image=outcome["sha256"],
        ):
            raise ValueError("Archived request or result changed")
    elif data != character_look.plan(brief)[0]:
        raise ValueError("Visual brief changed")
    if (
        data["subject"] != name
        or data["role"] != role
        or data["input"] != brief["portrait"]
        or data["parent"] != brief["portrait"]
        or outcome["status"] != "received"
        or outcome["sha256"] != bank.filehash(path)
    ):
        raise ValueError("Look or original reference changed")
    source = bank.read(bank.LOCK)[name]
    spec = source.get("portrait") or dict(
        files=dict(colour=brief["portrait"]), height=source["contour"]["height"]
    )
    if spec["files"]["colour"] != brief["portrait"]:
        raise ValueError("Wrong baseline portrait")
    portrait, a, _ = bank.registered(name, "portrait", spec)
    cache = bank.Cache(bank.BANK, False)
    with Image.open(path) as im:
        w, h = im.size
        top = np.asarray(im.crop((0, 0, w, h // 4)).convert("RGB"))
        face = bank.detect(top, [w // 4, 0, w // 2, h // 4]) or bank.detect(top)
        if not face:
            raise ValueError("Check face framing")
        im.thumbnail((150, 150))
        thumb = bank.image(cache, np.asarray(im.convert("RGB")))
    frame = dict(
        images=dict(colour=cache.blob(path.read_bytes(), "png")),
        box=[0, 0, w, h],
        crop=[0, 0, w, h],
        face=face,
        thumb=thumb,
    )
    row = dict(
        name=name,
        role=role,
        kind="body",
        size=[w, h],
        views=["Front"],
        inputs=dict(
            files=dict(colour=outcome["sha256"]),
            parent=data["parent"],
            prompt=bank.digest(data["prompt"].encode()),
            model=data["model"],
        ),
        frames=dict(Front=frame),
        stats={},
    )
    b = cache.blob(bank.encode(row), "json").split(".")[0]
    with bank.updating(bank.REVIEW / "catalog.json") as index:
        catalog = index.setdefault(name, {})
        catalog.setdefault(
            "portrait",
            dict(key=a, kind="face", title="Original concept", views=["Front"]),
        )
        old = catalog.get(role, {})
        version = role.removeprefix("fieldlook")
        title = "Clothed concept"
        if version == "2":
            title = "First wardrobe proposal"
        elif version and int(version) > 2:
            title = f"Wardrobe revision {int(version) - 2}"
        catalog[role] = dict(
            key=b,
            kind="body",
            title=title,
            views=["Front"],
        )
        if old.get("key") == b:
            for k in ("lineup", "revised"):
                if k in old:
                    catalog[role][k] = old[k]
    base = portrait["frames"]["Front"]["face"]
    print("Eye spans in pixels", base["pupil"], face["pupil"])
    print("Mean landmark gap in eye spans", distance(base, face))
    if outcome.get("usage"):
        print("Estimated USD", price(outcome["usage"]))
    print(f"http://127.0.0.1:5204/references/?person={name}&a={a}&b={b}&region=Face")
    return dict(
        name=name,
        a=a,
        b=b,
        size=[w, h],
        image=outcome["sha256"],
        usd=price(outcome["usage"]) if outcome.get("usage") else None,
    )


def lineup(revised=False):
    folder = Path(__file__).parent / "looks"
    anchors = bank.read(folder / "framing.json")
    rows = []
    for name in character_look.capture.DEV:
        framing = anchors[name]
        brief = bank.read(folder / (name + ".json"))
        if brief["subject"] != name or brief["slot"] != "fieldlook2":
            raise ValueError(f"Wrong brief for {name}")
        result = review(brief)
        if result["image"] != framing["image"]:
            raise ValueError(f"{name} framing belongs to another image")
        if not 0 <= framing["top"] < framing["sole"] <= result["size"][1]:
            raise ValueError("Check framing")
        rows.append(
            dict(
                **result,
                top=framing["top"],
                sole=framing["sole"],
                cm=framing["cm"],
                outfit=framing["outfit"],
            )
        )
    if revised:
        edits = bank.read(folder / "revisions.json")
        for i, row in enumerate(rows):
            name = row["name"]
            if name not in edits:
                continue
            candidates = []
            for change in edits[name]:
                version = change["version"]
                brief = bank.read(folder / f"{name}-{version}.json")
                if brief["subject"] != name or brief["slot"] != f"fieldlook{version}":
                    raise ValueError(f"Wrong revision for {name}")
                new = review(brief)
                if new["a"] != row["a"] or new["image"] != change["image"]:
                    raise ValueError(f"Changed identity reference or render for {name}")
                if not 0 <= change["top"] < change["sole"] <= new["size"][1]:
                    raise ValueError("Check framing")
                candidates.append(
                    dict(
                        **new,
                        top=change["top"],
                        sole=change["sole"],
                        cm=row["cm"],
                        outfit=change.get("outfit", row["outfit"]),
                        slot=brief["slot"],
                    )
                )
            rows[i] = dict(**candidates[-1], history=[row, *candidates[:-1]])
    stamp = bank.Cache(bank.BANK, False).blob(bank.encode(rows), "json").split(".")[0]
    with bank.updating(bank.REVIEW / "catalog.json") as index:
        for row in rows:
            index[row["name"]]["fieldlook2"]["revised" if revised else "lineup"] = stamp
    print(f"http://127.0.0.1:5204/references/?looks={stamp}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("brief", type=Path, nargs="?")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--lineup", action="store_true")
    mode.add_argument("--revised", action="store_true")
    args = cli.parse_args()
    if (args.lineup or args.revised) == bool(args.brief):
        cli.error("Pass one brief, --lineup or --revised")
    if args.lineup or args.revised:
        lineup(args.revised)
    else:
        review(bank.read(args.brief))
