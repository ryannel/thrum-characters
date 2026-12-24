"""Exercise a saved, editable animation against static commands on the same actor."""

import argparse
import hashlib
from collections import Counter
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw

from target import read, write, digest
from cache100 import valid
from archive101 import CACHE
from fixtures import prepared, reopen, command, pose, DEV
from inspection.dynamics import Motion
from inspection.regions import head_regions
from inspection.timing import Segment, blend
from inspection.projection import directions
from inspect_master import evaluated, render, bpy
from screen100 import reel, FPS
from interior import components
from studio import font


def curve(frames):
    return 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, frames + 1))


def schedule(names, steps):
    first = 1
    for a, b in zip(names, names[1:]):
        yield first, a, b, curve(steps)
        first += steps


def program(body, keys, program, actions):
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.render.fps = FPS
    if body.data.shape_keys.animation_data is not None:
        raise ValueError("Unexpected existing performance")
    active = sorted(set().union(*(row.keys() for row in actions.values())))
    for start, a, b, progress in program:
        for i, k in enumerate(progress):
            if start > 1 and i == 0:
                continue
            state = blend(actions[a], actions[b], k)
            for name in active:
                key = keys[name]
                key.value = state.get(name, 0.0)
                key.keyframe_insert(
                    data_path="value", frame=start + i, group="Delivery"
                )
    scene.frame_end = start + i
    scene.frame_set(1)
    body.data.shape_keys.animation_data.action.name = "Whole face • turn and speak"
    return active


def zones(rest, t, parts, raw):
    face = t[parts == 0]
    idx = np.unique(face)
    eyes = np.array([raw["limit"][ring].mean(0) for ring in raw["rings"]])
    mouth = raw["limit"][[474, 493]].mean(0)

    def bins(p):
        reg = head_regions(p, np.ones(len(p), bool), mouth, eyes)
        return np.array(["other", *reg.names])[reg.ids]

    labels = bins(rest[idx])
    s = bins(rest[face].mean(1))
    a, b, c = rest[face].astype(float).transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6.0
    weights = np.bincount(
        face.ravel(), weights=np.repeat(area, 3), minlength=len(rest)
    )[idx]
    return idx, labels, weights, Motion(rest, face, s, FPS), eyes.mean(0)


def sample(frame, mod):
    # Evaluate both paths on the same keyframe, including the animated
    # shape controls, skinning, subdivision and geometry-node drivers.
    mod.show_viewport = True
    v = evaluated(frame, False)
    mod.show_viewport = False
    w = evaluated(frame, False)
    mod.show_viewport = True
    if w.shape != v.shape:
        raise ValueError("Relief retopologized")
    return v, w


def embed(v, w, t):
    # Preserve the spatial response and also examine the signed amount along
    # the CURRENT scaffold normal. A correctly driven relief turns with skin.
    n = directions(w, t)
    d = v - w
    scalar = np.einsum("ij,ij->i", d, n)
    height = np.zeros_like(d)
    height[:, 0] = np.copysign(np.linalg.norm(d, axis=1), scalar)
    return height


def response(endpoints, ix, zones, weights, a, b, t):
    v, c = endpoints[a]
    w, d = endpoints[b]
    return {
        "surface": Segment.from_targets(v[ix], w[ix], zones, 0.18, weights),
        "spatial_relief": Segment.from_targets(
            (v - c)[ix], (w - d)[ix], zones, 0.012, weights
        ),
        "height": Segment.from_targets(
            embed(v, c, t)[ix], embed(w, d, t)[ix], zones, 0.012, weights
        ),
    }


def run(folder, tag="refined", steps=14, size=380):
    tick = monotonic()
    out = CACHE / valid(folder)
    cfg = read(out / (valid(tag) + ".json"))
    if cfg["actor"] not in DEV and not (out / "frozen.json").is_file():
        raise ValueError("Use the frozen protocol")
    dst = out / (tag + "play")
    dst.mkdir(exist_ok=False)
    raw = prepared(out, cfg)
    body, keys, rest, t, r = reopen(out, tag, cfg, cfg["level"])
    path = dst / "sequence.blend"
    seq = [
        "rest",
        *[s for s in ("smile", "aa", "brow") if s in cfg["controls"]],
        "rest",
    ]
    if len(seq) < 3:
        raise ValueError("No complete transition")
    actions = {a: command(cfg, a, tag) for a in cfg["controls"]}
    actions["rest"] = {}
    program_rows = list(schedule(seq, steps))
    mod = body.modifiers["Measured folds"]
    endpoints = {}
    for name in sorted(actions):
        pose(keys, actions[name])
        endpoints[name] = sample(1, mod)
    active = program(body, keys, program_rows, actions)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    filehash = digest(path)
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    body = bpy.data.objects["Master"]
    mod = body.modifiers["Measured folds"]
    keys = body.data.shape_keys.key_blocks
    for key in actions:
        name = "Fold_" + key
        image = bpy.data.images.get("Material · " + name)
        if (
            not image
            or not image.packed_file
            or hashlib.sha256(image.packed_file.data).hexdigest()
            != digest(out / tag / (name + ".png"))
        ):
            raise ValueError("Missing or altered embedded fold")
    if not mod.show_viewport or not mod.show_render:
        raise ValueError("Check embedded fields")
    x, labels, weight, material, focus = zones(rest, t, r, raw)
    film = dst / "orbit.mp4"
    dims = (size, 2 * round(size * 0.58))
    proc = reel(film, dims)
    total = steps * (len(seq) - 1) + 1
    track = []
    sections = []
    peak = 0.0
    stills = []
    summary = Counter()
    try:
        for start, a, b, s in program_rows:
            basis = response(endpoints, x, labels, weight, a, b, t)
            rows = {key: [] for key in basis}
            for j, u in enumerate(s):
                frame = start + j
                if j or start == 1:
                    v, w = sample(frame, mod)
                    state = blend(actions[a], actions[b], u)
                    miss = max(abs(keys[k].value - state.get(k, 0.0)) for k in active)
                    if miss > 2.0e-5:
                        raise ValueError("Dropped keyframe")
                    hits, _ = components(v, t, r)
                    info = material.add(frame, v)
                    peak = max(peak, miss)
                    phase = (frame - 1.0) / (total - 1.0)
                    ang = phase * 2.0 * np.pi
                    yaw = float(50.0 * np.sin(ang + 0.24))
                    pitch = float(13.0 * np.cos(2.0 * ang))
                    light = float(-59.0 * np.cos(2.0 * ang + 0.4))
                    im = render(
                        v,
                        t,
                        r,
                        focus=focus + [0.0, -23.0, -57.0],
                        span=243.0,
                        size=dims,
                        yaw=yaw,
                        pitch=pitch,
                        light=light,
                        up=25.0,
                    )
                    draw = ImageDraw.Draw(im)
                    text = ("%03d   " % frame) + (
                        a if j == 0 else b if j == steps else a + "  /  " + b
                    )
                    draw.text(
                        (10, dims[1] - 25), text, font=font(15, True), fill="#f3f5f2"
                    )
                    proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes())
                    if j in (0, steps // 2, steps):
                        stills.append(im)
                    here = dict(
                        frame=frame,
                        contacts=hits,
                        exposure_error=miss,
                        zones=info,
                        angle=[yaw, pitch, light],
                    )
                    if j in (0, steps):
                        name = a if j == 0 else b
                        target, base = endpoints[name]
                        here.update(
                            target=name,
                            endpoint_mm=float(np.linalg.norm(v - target, axis=1).max()),
                            scaffold_mm=float(np.linalg.norm(w - base, axis=1).max()),
                        )
                        if max(here["endpoint_mm"], here["scaffold_mm"]) > 0.003:
                            raise ValueError("Animation changed the pose")
                    track.append(here)
                for k, field in [
                    ("surface", v),
                    ("spatial_relief", v - w),
                    ("height", embed(v, w, t)),
                ]:
                    rows[k].append(basis[k].observe(field[x]))
            data = {k: ref.audit(s, rows[k], FPS) for k, ref in basis.items()}
            for k, channels in data.items():
                for zone, item in channels.items():
                    summary[k + "/" + item["status"]] += 1
            # Counterfactual control. Keep the actual broad motion and freeze the
            # measured height at the first state of the transition.
            flat = basis["height"].audit(s, [rows["height"][0]] * len(s), FPS)
            for k, reading in flat.items():
                if reading["status"] not in ("missing", "below_floor"):
                    raise ValueError("Failed frozen-height control")
            sections.append(
                dict(
                    frozen_height=flat,
                    first=start,
                    last=start + steps,
                    before=a,
                    after=b,
                    curve=s.tolist(),
                    **data
                )
            )
    finally:
        proc.stdin.close()
        if proc.wait():
            raise ValueError("Film encoding")
    board = Image.new(
        "RGB", (size * 3, dims[1] * ((len(stills) + 2) // 3)), (24, 36, 45)
    )
    for j, p in enumerate(stills):
        board.paste(p, (j % 3 * size, j // 3 * dims[1]))
    board.save(dst / "stops.jpg", quality=95, subsampling=0)
    report = dict(
        actor=cfg["actor"],
        stage=tag,
        master=cfg[tag],
        sequence=filehash,
        movie=digest(film),
        seconds=round(monotonic() - tick, 2),
        frames=len(track),
        fps=FPS,
        steps=steps,
        level=cfg["level"],
        max_control_error=peak,
        contact_frames=sum(bool(q["contacts"]) for q in track),
        max_endpoint_mm=max(q.get("endpoint_mm", 0.0) for q in track),
        totals=dict(summary),
        segments=sections,
        track=track,
    )
    write(dst / "result.json", report)
    print(
        folder,
        report["seconds"],
        report["contact_frames"],
        report["max_endpoint_mm"],
        dict(summary),
        flush=True,
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder")
    cli.add_argument("--tag", default="refined")
    cli.add_argument("--steps", type=int, default=14)
    cli.add_argument("--size", type=int, default=380)
    run(**vars(cli.parse_args()))
