"""Compare silhouette motion, absolute position and held directions separately."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from inspection.records import Record, contract
from inspection import chin_motion as cm
import chin103
from mouth103 import read, OUT, CACHE, identity, valid, checksum
from plates import label, INK, BG, MINT, AMBER, MUTED


def scores(ref, record):
    angles = np.radians(np.arange(5.0, 90.0, 10.0))
    uv = np.c_[np.cos(angles), np.sin(angles)]

    def support(entry, k):
        return np.sum(np.asarray(entry[k]) * uv, axis=1)

    def rms(p):
        return float(np.sqrt(np.mean(p**2)))

    delta = np.array(ref["support"]) - record["support"]
    return dict(
        front=abs(ref["front"] - record["front"]),
        down=abs(ref["down"] - record["down"]),
        travel=rms(delta[1:-1]),
        held=rms(delta[[0, -1]]),
        rest_offset=rms(support(ref, "neutral") - support(record, "neutral")),
        posed_offset=rms(support(ref, "active") - support(record, "active")),
    )


def report(tag, witness, setting="origin2", skull_tag="skullcheck3"):
    src = OUT / valid(witness)
    data = read(src / "supports.json")
    sub = data["master"]
    if (
        data["setting"] != checksum(CACHE / setting / "placement.json")
        or data["skull"] != checksum(CACHE / skull_tag / "pairs.json")
        or sub != identity(sub["tag"])
    ):
        raise ValueError("Check rig and sources")
    rules = contract([Path(__file__), Path(chin103.__file__), Path(cm.__file__)])
    out = CACHE / valid(tag)
    book = Record(
        read(CACHE / setting / "placement.json")["actor"],
        sub["tag"] + "_l" + str(data["level"]),
        sub["sha"],
        "fit",
        "chin",
        rules,
    )
    out.mkdir()
    for name, row in data["reports"].items():
        a, b = name.rsplit("_", 1)
        file = valid(name) + ".jpg"
        (out / file).write_bytes((src / file).read_bytes())
        case = book.case(
            a,
            b,
            [row["references"], data["setting"], data["skull"], data["level"]],
            plate=file,
        )
        photo = row["tests"]["photo"]
        for key, table in row["tests"].items():
            if key == "photo":
                continue
            zone = key.replace("/", ".")
            if set(table) != set(photo):
                raise ValueError("Different windows")
            raw = [
                scores(photo[t], v)
                for t, v in table.items()
                if not ("failed" in v or "failed" in photo[t])
            ]
            for channel in (
                "front",
                "down",
                "travel",
                "held",
                "rest_offset",
                "posed_offset",
            ):
                values = [s[channel] for s in raw]
                error = float(np.median(values)) if len(values) >= 5 else None
                status = (
                    "insufficient"
                    if error is None
                    else "failed" if error > 1.5 else "inspect"
                )
                book.add(
                    case,
                    zone,
                    channel,
                    status,
                    "mm",
                    error=error,
                    tolerance=0.3,
                    coverage=len(raw) / len(table),
                    windows=values,
                )
    book.save(
        out,
        witness=checksum(src / "supports.json"),
        units="Nominal projected mm",
        source=witness,
    )
    print(tag, len(book.cases), len(book.rows))


def pair(tag, old, new, states=("aa_left", "smile_right")):
    out = OUT / valid(tag)
    out.mkdir()
    roots = [OUT / valid(x) for x in (old, new)]
    a, b = [read(x / "supports.json") for x in roots]
    if any(a[x] != b[x] for x in ("level", "setting", "skull")):
        raise ValueError("Changed evidence")
    w, h = 310, 306
    board = Image.new("RGB", (960, 56 + len(states) * 377 + 33), BG)
    g = ImageDraw.Draw(board)
    for i, title in enumerate(["Reference", "Before", "Measured motion"]):
        label(g, (10 + 315 * i, 13), title, 21, INK, True)
    for j, key in enumerate(states):
        y = 51 + j * 377
        one, two = [row["reports"][valid(key)] for row in (a, b)]
        if (
            one["references"] != two["references"]
            or one["tests"]["photo"] != two["tests"]["photo"]
        ):
            raise ValueError("Changed observation")
        photos = [Image.open(x / (key + ".jpg")) for x in roots]
        for i, (current, v, num) in enumerate(
            [(one, "photo", 0), (one, "live/recorded", 0), (two, "live/recorded", 1)]
        ):
            x = 10 + 315 * i
            dx = 10 if not i else 325
            board.paste(photos[num].crop((dx, 68, dx + w, 68 + h)), (x, y))
            m = current["tests"][v]["52/21"]
            label(
                g,
                (x, y + 314),
                f"Forward {m['front']:+.1f}     Down {m['down']:+.1f}",
                18,
                MINT if i == 0 else INK,
                True,
            )
            label(g, (x, y + 339), key.replace("_", "   /   ").upper(), 14, MUTED)
        for im in photos:
            im.close()
    label(
        g,
        (10, board.height - 33),
        "Orange at rest      ·      Green in motion      ·      Projected mm      ·      Same camera throughout each row",
        16,
        INK,
    )
    board.save(out / "pair.jpg", quality=97, subsampling=0)
    print(tag)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("witness")
    cli.add_argument("--before")
    cfg = cli.parse_args()
    if cfg.before:
        pair(cfg.tag, cfg.before, cfg.witness)
    else:
        report(cfg.tag, cfg.witness)
