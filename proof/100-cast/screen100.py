"""Sample the reopened performance under a moving key and a turning camera."""

import argparse
import subprocess
import time
import numpy as np
from PIL import Image, ImageDraw

from target import HOME, SUBJECT, write, read, digest
from cache100 import valid
from reach import END, FPS
from rehearsal import BEATS, eased
from studio import save, board, mat, font
from inspect_master import open_file, evaluated, render
from interior import components
from perform import openings


def shot(f):
    time = (f - 1) / (END - 1)
    yaw = eased(f, (1, -19), (36, 12), (69, 36), (109, -12), (145, -19))
    pitch = -4.5 * np.cos(2 * np.pi * time)
    light = -45 * np.cos(2 * np.pi * time + 1.4)
    span = eased(f, (1, 267), (36, 208), (69, 214), (116, 201), (145, 267))
    focus = [
        0,
        eased(f, (1, 1589), (43, 1573), (67, 1563), (102, 1572), (145, 1589)),
        105,
    ]
    return np.array(focus), span, yaw, pitch, float(light)


def reel(path, size):
    return subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "%dx%d" % size,
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def summary(stills, out, title, stem):
    boxes = []
    for f, name in BEATS:
        im = stills[f].resize((266, 304), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (266, 338), (30, 40, 47))
        tile.paste(im)
        ImageDraw.Draw(tile).text(
            (10, 309), f"{f:03d}    {name}", font=font(18), fill="#efece6"
        )
        boxes.append(tile)
    save(
        board([boxes[i : i + 4] for i in range(0, len(boxes), 4)], title=title),
        out / (stem + ".jpg"),
    )


def prepare(label, level):
    import bpy

    out = HOME / valid(label)
    body, rig = open_file(out)
    master = read(out / "master.json")
    if master["rehearsal"]["take"] != digest(out / "take.json"):
        raise ValueError("Choreography changed")
    if any(n not in bpy.data.actions for n in master["rehearsal"]["original_actions"]):
        raise ValueError("Missing previous body actions")
    mod = body.modifiers["Sculpt detail"]
    if not 0 <= level <= mod.total_levels:
        raise ValueError("Missing level")
    mod.levels = mod.render_levels = level
    keys = body.data.shape_keys.key_blocks
    return out, rig, keys, read(out / "take.json")


def audit(label, level=2, step=1, movie=0):
    start = time.monotonic()
    out, rig, keys, record = prepare(label, level)
    if step < 1 or (movie and (step != 1 or movie < 280 or movie % 2)):
        raise ValueError("Need whole frames at an even width")
    v, t, r = evaluated(1)
    top = (v[t, 1].mean(1) > 1450) & (v[t, 2].mean(1) > 12)
    visible = v[t, 1].min(1) > 1300
    face, group = t[top], r[top]
    indices = np.unique(face)
    rows = []
    previous = None
    check = set(range(1, END + 1, step)) | set(dict(BEATS))
    stills = {}
    name = f"take{level}"
    size = (movie, 2 * round(movie * 4 / 7)) if movie else None
    proc = reel(out / (name + ".mp4"), size) if movie else None
    try:
        for record_frame in record["frames"]:
            f = record_frame["frame"]
            if f not in check:
                continue
            p = evaluated(f, False)
            if p.shape != v.shape or not np.isfinite(p).all():
                raise ValueError("Invalid frame")
            diff = max(
                abs(keys[k].value - a) for k, a in record_frame["weights"].items()
            )
            if diff > 2e-6:
                raise ValueError(f"Stale animation: {f} {diff}")
            contacts, _ = components(p, face, group)
            delta = (
                np.linalg.norm(p[indices] - previous, axis=1).max()
                if previous is not None
                else 0
            )
            previous = p[indices]
            frame = dict(
                frame=f,
                contacts=contacts,
                weight_err=diff,
                jaw=rig.pose.bones["Jaw"].rotation_euler.x,
                step=float(delta),
            )
            if f in dict(BEATS) or f in (46, 133):
                frame["openings"] = openings(p, face, group, p)
            if f in dict(BEATS) or contacts:
                print(f, contacts, frame.get("openings"), flush=True)
            rows.append(frame)
            if proc:
                focus, span, yaw, pitch, light = shot(f)
                im = render(
                    p,
                    t[visible],
                    r[visible],
                    focus=focus,
                    span=span,
                    size=size,
                    yaw=yaw,
                    pitch=pitch,
                    light=light,
                )
                proc.stdin.write(im.tobytes())
                if f in dict(BEATS):
                    stills[f] = im
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("Movie encoding failed")
    if proc:
        summary(
            stills,
            out,
            SUBJECT.title + "    /    Facial motion    ·    Blender playback",
            name,
        )
    write(
        out / (name + ".json"),
        dict(
            source=digest(out / SUBJECT.blend),
            level=level,
            step=step,
            frames=rows,
            seconds=round(time.monotonic() - start, 3),
        ),
    )
    print(
        "sampled",
        len(rows),
        "intersections",
        sum(bool(q["contacts"]) for q in rows),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--step", type=int, default=1)
    cli.add_argument("--movie", type=int, default=0)
    audit(**vars(cli.parse_args()))
