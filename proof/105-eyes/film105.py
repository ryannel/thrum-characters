"""Cross a moving light and camera with the existing scored 130-frame facial take."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from light105 import stage, OUT, HOME, bpy, valid, write, read, digest
from passage import sequence
from screen100 import reel, FPS
from multires import array
from plates import label, INK, BG, MINT, MUTED
from inspection.records import signature


def alignment(scene):
    graph = bpy.context.evaluated_depsgraph_get()

    def positions(name):
        o = scene.objects[name].evaluated_get(graph)
        mat = np.array(o.matrix_world)
        return (array(o.data) @ mat[:3, :3].T + mat[:3, 3]) * 1000.0

    error = {}
    for s in ["Left", "Right"]:
        globe = "Eye" + s
        if not "Chamber " + globe in scene.objects:
            continue
        eye = positions(globe)
        inside = positions("Chamber " + globe)
        cap = eye[0]
        axis = eye[0] - eye[-1]
        axis /= np.linalg.norm(axis)
        if len(inside) != 2 + 40 * 96:
            raise ValueError("Check aperture topology")
        posterior = cap - 0.55 * axis
        well = cap - (3.70 + 0.48) * axis
        z = float(
            max(
                np.linalg.norm(inside[0] - posterior),
                np.linalg.norm(inside[1 + 32 * 96] - well),
            )
        )
        if not z < 0.002:
            raise ValueError(f"Optical parts separated by {z} mm in {s}")
        error[s] = z
    return error


def motion(out, master, side, level, pixels, samples, width, hop):
    started = monotonic()
    sha, scene, pose = stage(master, level, pixels, samples, side, width)
    scene.render.use_persistent_data = True
    takes = list(sequence(read(HOME / valid(master) / "recipes.json")["actions"]))
    exposure = (
        read(HOME / master / "master.json")
        .get("corneal_surface", {})
        .get("optical_interior", False)
    )
    rows = []
    for i, (name, stop, ctrl) in enumerate(takes):
        f = i / (len(takes) - 1.0)
        angle = 12.0 + 53.0 * np.sin(np.pi * f) ** 2
        pitch = 10.0 * np.sin(2.0 * np.pi * f) - 2.0
        light = -52.0 * np.cos(2.0 * np.pi * f) - 8.0
        rec = pose(
            name, override=(name, angle, pitch, 0.0, 0.0, 0.0, light), controls=ctrl
        )
        errors = alignment(scene)
        if len(errors) != (2 if exposure else 0):
            raise ValueError("Lost interior")
        rec.update(frame=i, errors=errors)
        path = out / f"{master}{i:03}.png"
        receipt = path.with_suffix(".json")
        if i % hop == 0 or stop:
            settings = signature(
                dict(
                    master=sha,
                    side=side,
                    level=level,
                    pixels=pixels,
                    samples=samples,
                    width=width,
                    ctrl=ctrl,
                    angle=angle,
                    pitch=pitch,
                    light=light,
                )
            )
            if receipt.exists():
                prior = read(receipt)
                if prior != {"settings": settings, "file": digest(path)}:
                    raise ValueError("Conflicting cached frame")
            else:
                if path.exists():
                    raise FileExistsError(path)
                scene.render.filepath = str(path)
                bpy.ops.render.render(write_still=True)
                write(receipt, dict(settings=settings, file=digest(path)))
            rec.update(file=path.name, image=digest(path))
        rows.append(rec)
        if stop or i % 10 == 0:
            print(master, i, name, errors, round(monotonic() - started, 2), flush=True)
    return dict(
        master=master, sha=sha, frames=rows, seconds=round(monotonic() - started, 2)
    )


def compose(out, versions, pixels, hop):
    height = round(0.62 * pixels)
    size = (2 * pixels + 32, height + 88 + (height % 2))
    seq = [r for r in versions[0]["frames"] if "file" in r]
    alt = [r for r in versions[1]["frames"] if "file" in r]
    rendered = []
    for row, other in zip(seq, alt, strict=True):
        if any(
            row[k] != other[k]
            for k in ("frame", "controls", "yaw", "pitch", "theta", "pose")
        ):
            raise ValueError("Different clip")
        page = Image.new("RGB", size, BG)
        d = ImageDraw.Draw(page)
        for j, (r, title) in enumerate(
            zip((row, other), ("Earlier surface", "Cornea and iris"))
        ):
            x = 10 + j * (pixels + 12)
            label(d, (x, 10), title, 21, MINT if j else INK, True)
            path = out / r["file"]
            if digest(path) != r["image"]:
                raise ValueError("Changed frame")
            with Image.open(path) as piece:
                if piece.size != (pixels, height):
                    raise ValueError("Check dimensions")
                page.paste(piece.convert("RGB"), (x, 44))
        k = row["frame"]
        label(
            d,
            (10, height + 53),
            str(k + 1).zfill(3) + "    /    " + row["pose"].replace("+", " + "),
            18,
            INK,
        )
        label(
            d,
            (pixels + 22, height + 53),
            f"View {row['yaw']:.0f}°    ·    Light {row['theta']:.0f}°",
            18,
            MUTED,
        )
        rendered.append(page)
    if hop == 1:
        target = out / "cornea.mp4"
        if target.exists():
            raise FileExistsError(target)
        film = reel(target, size)
        try:
            for im in rendered:
                film.stdin.write(im.tobytes())
        finally:
            film.stdin.close()
        if film.wait() != 0:
            raise ValueError("Encoder failed")
    for start in range(0, len(rendered), 20):
        w = round(size[0] * 0.285)
        h = round(size[1] * 0.285)
        board = Image.new("RGB", (w * 4, h * 5), BG)
        for j, item in enumerate(rendered[start : start + 20]):
            board.paste(
                item.resize((w, h), Image.Resampling.LANCZOS),
                (w * (j % 4), h * (j // 4)),
            )
        board.save(out / f"overview{start:03}.jpg", quality=96, subsampling=0)
    return len(rendered)


def run(
    tag,
    masters=("slip3", "corneas2"),
    side="Right",
    level=2,
    pixels=444,
    samples=16,
    width=47.0,
    hop=1,
    resume=False,
):
    started = monotonic()
    out = OUT / valid(tag)
    out.mkdir(exist_ok=resume)
    if (out / "clip.json").exists():
        raise FileExistsError(tag)
    versions = [
        motion(out, valid(m), side, level, pixels, samples, width, hop) for m in masters
    ]
    count = compose(out, versions, pixels, hop)
    write(
        out / "clip.json",
        dict(
            versions=versions,
            fps=FPS,
            hop=hop,
            level=level,
            side=side,
            rendered=count,
            pixels=pixels,
            samples=samples,
            width=width,
            seconds=round(monotonic() - started, 2),
        ),
    )
    print(tag, count, round(monotonic() - started, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--masters", nargs=2, default=("slip3", "corneas2"))
    cli.add_argument("--side", choices=["Left", "Right"], default="Right")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--width", type=float, default=47.0)
    cli.add_argument("--samples", type=int, default=16)
    cli.add_argument("--pixels", type=int, default=444)
    cli.add_argument("--hop", type=int, default=1)
    cli.add_argument("--resume", action="store_true")
    run(**vars(cli.parse_args()))
