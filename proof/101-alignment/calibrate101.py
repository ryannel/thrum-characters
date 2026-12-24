"""Calibrate on two archives. Score separately on a third archive, then in study 100."""

import argparse
from time import monotonic
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from safetensors.torch import save_file, load_file
from archive101 import (
    CACHE,
    FIT,
    VALIDATE,
    samples,
    field_path,
    MIRRORS,
    encoder,
    data,
    Sample,
)
from cache100 import valid, write, read
from inspection.records import checksum, signature
import inspection.oral_probe as probe
from inspection.oral_probe import encode, classify, fit, resize

GROUPS = {
    "opening": (3, 4, 5, 6, 7),
    "enamel": (3, 7),
    "tongue": (6,),
    "lips": (1, 2),
    "upper": (7,),
    "lower": (3,),
}
PALETTE = np.uint8(
    [
        [24, 33, 45],
        [216, 100, 91],
        [146, 67, 86],
        [235, 179, 93],
        [85, 87, 143],
        [166, 107, 149],
        [50, 208, 186],
        [245, 230, 190],
    ]
)


def evaluation(
    tag="angles", actions=("smile", "aa", "ee", "labial", "oo", "bite"), reserve=False
):
    from cast101 import sources

    for shot in sources(actions, tag, reserve=reserve):
        name = valid("_".join(("nessa", shot.action, shot.bearing)))
        yield Sample(
            name, shot.rgb, None, shot.source, "nessa", shot.bearing, shot.action
        )


def load(sensor, label, s):
    return [
        encode(s, side, sensor.cached(field_path(label, s, side), data(s, side)))
        for side in MIRRORS
    ]


def inputs(s):
    from inspection.sam import stamp

    return dict(name=s.name, source=s.sha, rgb=stamp(s.rgb))


def train(sensor, base, out, seed, epochs):
    seen = {}
    bag = []
    for s in samples(FIT):
        seen[s.name] = inputs(s)
        bag.extend(load(sensor, base, s))
    model = fit(bag, seed, epochs)
    path = out / "reading.safetensors"
    if path.exists():
        raise FileExistsError(path)
    save_file(model.state_dict(), path)
    write(
        out / "receipt.json",
        dict(
            version=sensor.version,
            model=checksum(path),
            code=checksum(Path(probe.__file__)),
            seed=seed,
            epochs=epochs,
            examples=seen,
        ),
    )
    return model


def restore(sensor, source):
    info = read(source / "receipt.json")
    path = source / "reading.safetensors"
    if (
        info["model"] != checksum(path)
        or info["code"] != checksum(Path(probe.__file__))
        or info["version"] != sensor.version
    ):
        raise ValueError("Check probe")
    model = probe.Readout()
    model.load_state_dict(load_file(path))
    return model.eval()


def compare(prob, expected):
    guess = prob.argmax(-1)
    results = {}
    for channel, tags in GROUPS.items():
        a = np.isin(guess, tags)
        b = np.isin(expected, tags)
        denom = (a | b).sum()
        if denom > 40:
            results[channel] = [
                int((a & b).sum()),
                int(denom),
                int(a.sum()),
                int(b.sum()),
            ]
    return results


def assess(sensor, model, base, out, batch):
    records = {}
    cells = []
    for s in batch:
        elapsed = monotonic()
        prob = classify(model, load(sensor, base, s))
        filename = out / (s.name + ".npz")
        with filename.open("xb") as h:
            np.savez_compressed(h, prob=prob)
        p = resize(prob.mean(0), s.rgb.shape)
        heat = PALETTE[p.argmax(-1)]
        stats = dict(input=inputs(s), hash=checksum(filename))
        cell = [s.rgb]
        if s.labels is not None:
            stats["scores"] = compare(p, s.labels)
            cell.append(PALETTE[s.labels])
        cell.append(heat)
        name = s.name + "    " + str(round(monotonic() - elapsed, 2)) + " s"
        cells.append((name, np.hstack(cell)))
        records[s.name] = stats
        print(name, flush=True)
    total = {}
    for channel in GROUPS:
        measured = [
            r["scores"][channel]
            for r in records.values()
            if channel in r.get("scores", {})
        ]
        if measured:
            total[channel] = dict(
                tests=len(measured),
                pooled=round(
                    sum(x[0] for x in measured) / sum(x[1] for x in measured), 4
                ),
                median=round(float(np.median([x[0] / x[1] for x in measured])), 4),
            )
    if total:
        print(total)
    for begin in range(0, len(cells), 10):
        w, h = cells[0][1].shape[1] // 2, 220
        sheet = Image.new("RGB", (w * 2, h * 5), (24, 33, 45))
        pen = ImageDraw.Draw(sheet)
        for i, (name, imgs) in enumerate(cells[begin : begin + 10]):
            x, y = i % 2 * w, i // 2 * h
            sheet.paste(
                Image.fromarray(imgs).resize((w - 4, 200), Image.Resampling.LANCZOS),
                (x, y),
            )
            pen.text((x + 4, y + 201), name)
        sheet.save(out / f"page{begin//10}.jpg", quality=95, subsampling=0)
    return dict(results=records, summary=total)


def run(label, base, source, actor, seed, epochs, actions, records):
    start = monotonic()
    out = CACHE / valid(label)
    out.mkdir(exist_ok=False)
    sensor = encoder()
    origin = CACHE / valid(source) if source else out
    if not source:
        model = train(sensor, base, out, seed, epochs)
    else:
        model = restore(sensor, origin)
    batch = samples(VALIDATE) if actor == "ren" else evaluation(records, actions)
    stats = assess(sensor, model, base, out, batch)
    elapsed = round(monotonic() - start, 2)
    write(
        out / "probes.json",
        dict(
            model=origin.name,
            calibration=checksum(origin / "receipt.json"),
            actor=actor,
            seconds=elapsed,
            **stats,
        ),
    )
    print(label, elapsed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("--base", default="oral1")
    cli.add_argument("--source")
    cli.add_argument("--actor", choices=("ren", "nessa"), default="ren")
    cli.add_argument("--seed", type=int, default=13)
    cli.add_argument("--epochs", type=int, default=10)
    cli.add_argument("--records", default="angles")
    cli.add_argument(
        "--actions", nargs="+", default=["smile", "aa", "ee", "labial", "oo", "bite"]
    )
    run(**vars(cli.parse_args()))
