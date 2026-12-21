"""Rescore different solve memberships under identical nominal cameras for the viewer."""

import argparse
import json
import numpy as np
from bank import LOCK, read, filehash, verify
from fields import canonical_sources
from rough import HOME, recipe, study
from sculpt.evidence import decode
from sculpt.job import frame_images
from sculpt.store import Cache, atomic, encode, key
from sculpt.surface import Surface
from sculpt.checks import measure
from raster import raster


def record(code):
    path = HOME / "review" / (code + ".json")
    if filehash(path) != code:
        raise ValueError(code)
    return read(path)


def region(mesh, obs):
    """External profile and overshoot. No pressure inference."""
    h, w = obs.z.shape
    xy = obs.camera.project(mesh.xyz)
    rendered = raster(xy, mesh.faces, w, h)[0] >= 0
    target = obs.foreground
    y, x = np.indices((h, w))
    t = (y - obs.camera.offset[1]) / np.ptp(np.nonzero(target)[0]) + 0.5
    use = (t > 0.21) & (t < 0.355)
    if obs.name == "Front":
        use = (
            (t > 0.4)
            & (t < 0.61)
            & (abs(x - obs.camera.offset[0]) > obs.camera.scale * 0.22)
        )
    result = dict(
        missed=int((target & use & ~rendered).sum()),
        outside=int((rendered & use & ~target).sum()),
        total=int((use & target).sum()),
    )
    if obs.name == "Left":
        ok = use[:, 0] & rendered.any(1) & target.any(1)
        error = (rendered.argmax(1) - target.argmax(1))[ok] / obs.camera.scale
        result.update(
            frontMAEmm=round(float(1000 * np.abs(error).mean()), 2), rows=int(ok.sum())
        )
    return result


def compare(name, role, counts):
    spec = read(LOCK)[name][role]
    verify(name, role, spec)
    cfg = recipe(name, role, spec)
    files = canonical_sources(name, role, spec)
    cache = Cache(HOME, False)
    pairs = list(decode([files[k] for k in ("colour", "depth", "normal")], cfg))
    frames = [
        dict(
            **o.record(),
            **meta,
            name=o.name,
            images=frame_images(cache, o, rgb, cfg["range"]),
            bias=0,
        )
        for o, rgb, meta in pairs
    ]
    report = {}
    stamp = key([spec, frames, "raw nominal cameras"])
    for count in counts:
        run = study(name, role, count)
        trial = record(run["builds"]["both"])
        used = [f["name"] for f in trial["frames"] if f["used"]]
        for stage, original in run["builds"].items():
            d = record(original)
            path = HOME / "review" / d["glb"]
            if filehash(path) != path.stem:
                raise ValueError("Wrong GLB")
            mesh, _ = Surface.reload(path)
            stats = measure(mesh, [o for o, _, _ in pairs], 0.03)
            d["stats"]["views"] = stats
            tag = {"front6": "6 front", "rear6": "6 rear"}.get(count, str(len(used)))
            label = f"{tag} · {d['label']}"
            d.update(
                subject=f"{name}-{role}-common",
                title=f"{name.title()} · Fixed cameras",
                registration=stamp,
                calibration=stamp,
                original=original,
                stage=f"{count}-{stage}",
                label=label,
                frames=[dict(f, used=f["name"] in used) for f in frames],
                decision="Nominal views at matched scale. No depth offset in scoring. Asterisks flag views withheld from either fit. Generated cells can share errors.",
            )
            code = cache.blob(encode(d), "json").split(".")[0]
            atomic(HOME / "review/catalog" / (code + ".json"), encode(dict(key=code)))
            report[d["stage"]] = dict(
                key=code,
                original=original,
                used=used,
                components=d["stats"]["topology"]["components"],
                cameras={
                    f["name"]: f["search"] for f in trial["frames"] if "search" in f
                },
                probes={
                    o.name: region(mesh, o)
                    for o, _, _ in pairs
                    if o.name in ("Front", "Left")
                },
                scores={
                    k: [
                        round(s, 5)
                        for s in [v["iou"], v["depth"]["within"], v["angle"]["within"]]
                    ]
                    for k, v in stats.items()
                },
            )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name")
    cli.add_argument("role")
    cli.add_argument(
        "--counts",
        nargs="+",
        choices=["4", "6", "8", "front6", "rear6"],
        default=["4", "6", "8"],
    )
    args = cli.parse_args()
    print(
        json.dumps(
            compare(
                args.name,
                args.role,
                [int(s) if s.isdigit() else s for s in args.counts],
            ),
            indent=2,
        )
    )
