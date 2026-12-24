"""Sample the evaluated Blender file in a fresh process, including driven geometry."""

import time
import os
import argparse
import subprocess
import numpy as np
from PIL import Image
from target import SUBJECT, HOME, ROOT, read, write, digest

os.environ.setdefault("BLENDER_USER_RESOURCES", str(ROOT / ".cache/blender-user"))
import bpy
from master import AXES
from multires import array
from reach import FPS, END
from studio import image, buffer, surface_normals, board, save, mat


def open_file(folder):
    path = folder / SUBJECT.blend
    if digest(path) != read(folder / "master.json")["sha256"]:
        raise ValueError("Check saved master")
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    return bpy.data.objects["Master"], bpy.data.objects["Deformation"]


def evaluated(frame, topology=True):
    scene = bpy.context.scene
    scene.frame_set(frame)
    graph = bpy.context.evaluated_depsgraph_get()
    graph.update()
    offset = 0
    positions = []
    faces = []
    regions = []
    palette = {
        "Clay": 0,
        "Globe": 1,
        "Iris relief": 2,
        "Pupil relief": 3,
        "Teeth": 4,
        "Tongue": 5,
        "Gingiva": 6,
    }
    for key in ("Master", "EyeLeft", "EyeRight", "Tongue", "Teeth"):
        obj = bpy.data.objects[key].evaluated_get(graph)
        mesh = obj.data
        mat = np.array(obj.matrix_world)
        vertices = (array(mesh) @ mat[:3, :3].T + mat[:3, 3]) @ AXES
        if topology:
            mesh.calc_loop_triangles()
            tri = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", tri.ravel())
            material = np.empty(len(tri), np.int32)
            mesh.loop_triangles.foreach_get("material_index", material)
            regions.append(
                np.array([palette.get(a.name, 0) for a in mesh.materials], np.uint8)[
                    material
                ]
            )
            faces.append(tri + offset)
        offset += len(vertices)
        positions.append(vertices)
    v = (np.vstack(positions) * 1.0e3).astype("f")
    if not topology:
        return v
    return v, np.vstack(faces), np.concatenate(regions)


def render(
    v,
    f,
    region,
    focus=(0, 857, 38),
    span=1840,
    size=(534, 886),
    yaw=-21,
    pitch=0,
    light=-35,
    up=31,
    n=None,
):
    buf = buffer(v, f, focus, size=size, span=span, yaw=yaw, pitch=pitch, n=n)
    palette = np.array(
        [
            [0.805, 0.802, 0.785],
            [0.86, 0.85, 0.82],
            [0.28, 0.30, 0.31],
            [0.045, 0.047, 0.05],
            [0.91, 0.89, 0.83],
            [0.48, 0.43, 0.42],
            [0.53, 0.49, 0.45],
        ],
        "f",
    )
    base = palette[region[buf[0]]]
    return image(buf, base=base, light=light, up=up)


def gallery(out):
    body, rig = open_file(out)
    v, f, r = evaluated(1)
    n = surface_normals(v, f)
    neutral = [
        render(v, f, r, n=n, size=(560, 948), yaw=y, pitch=p, light=azimuth)
        for y, p, azimuth in [(0, 0, -38), (-34, 4, 50), (-88, -1, -50), (149, -6, -37)]
    ]
    save(
        board(
            [neutral],
            ["Front", "Three-quarter", "Profile", "Rear"],
            f"{SUBJECT.title}        ·        Editable body sculpt     /     Blender readback",
        ),
        out / "body.jpg",
        1860,
    )
    upper = [
        render(
            v,
            f,
            r,
            n=n,
            focus=(0, 1583, 52),
            span=291,
            size=(588, 650),
            yaw=y,
            pitch=p,
            light=azimuth,
        )
        for y, p, azimuth in [(0, 0, -44), (-25, 7, 47), (-75, -5, -38)]
    ]
    save(board([upper]), out / "portrait.jpg", 1360)
    posed = []
    for frame, y, p, azimuth in [
        (1, 0, 0, -42),
        (42, -38, 0, 52),
        (95, -71, 6, -29),
        (104, 144, -11, -56),
    ]:
        vp = evaluated(frame, False)
        posed.append(
            render(vp, f, r, yaw=y, pitch=p, light=azimuth, size=(615, 850), span=1930)
        )
    save(
        board(
            [posed],
            ["Neutral", "Reach", "Bend", "Weight shift"],
            f"{SUBJECT.title}        ·        Rig check     /     Blender readback",
        ),
        out / "poses.jpg",
        1650,
    )
    print(
        "reload",
        len(v),
        len(f),
        "controls",
        len(body.data.shape_keys.key_blocks) - 1,
        "rig",
        len(rig.data.bones),
    )


def movie(out, level=2):
    body, rig = open_file(out)
    mod = body.modifiers["Sculpt detail"]
    mod.levels = min(level, mod.total_levels)
    v, f, r = evaluated(1)
    w, h = 940, 976
    timeline = []
    dest = out / "motion.mp4"
    proc = subprocess.Popen(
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
            f"{w}x{h}",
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
            str(dest),
        ],
        stdin=subprocess.PIPE,
    )
    contact = []
    prev = None
    for frame in range(1, END + 1):
        p = (frame - 1) / (END - 1)
        pts = evaluated(frame, False)
        if not np.isfinite(pts).all() or pts.shape != v.shape:
            raise ValueError("Changing topology")
        foot = np.stack(
            [
                np.asarray(rig.pose.bones[side + "Foot"].head)
                for side in ("Left", "Right")
            ]
        )
        if frame == 1:
            foot0 = foot
        info = dict(
            frame=frame,
            plant_mm=float(np.linalg.norm(foot - foot0, axis=1).max() * 1000),
            floor_mm=float(pts[:, 1].min()),
            between_mm=0.0
            if prev is None
            else float(np.max(np.linalg.norm(pts - prev, axis=1))),
        )
        angle = -18 - 360 * p
        tilt = 9 * np.sin(p * 2 * np.pi)
        xy = (pts - [0, 857, 38]) @ mat(angle, tilt)[:2].T
        info["border_px"] = float(
            (np.array([w, h]) * 0.5 - abs(xy).max(0) * h / 1930).min()
        )
        timeline.append(info)
        prev = pts
        img = render(
            pts,
            f,
            r,
            size=(w, h),
            yaw=-18 - 360 * p,
            pitch=9 * np.sin(p * 2 * np.pi),
            light=-50 * np.cos(2 * np.pi * p),
            span=1930,
        )
        if frame % 6 == 1 and frame != END:
            contact.append(img.resize((215, 224), Image.Resampling.LANCZOS))
        proc.stdin.write(img.tobytes())
        if frame % 24 == 1:
            print(frame, info, flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise ValueError("Encoding")
    save(
        board([contact[i : i + 6] for i in range(0, len(contact), 6)]),
        out / "frames.jpg",
    )
    write(
        out / "motion.json",
        dict(
            frames=timeline,
            level=mod.levels,
            sha256=digest(dest),
            source=digest(out / SUBJECT.blend),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", default="block")
    cli.add_argument("--movie", action="store_true")
    cli.add_argument("--level", type=int, default=2)
    args = cli.parse_args()
    t = time.monotonic()
    if args.movie:
        movie(HOME / args.label, args.level)
    else:
        gallery(HOME / args.label)
    print("elapsed", round(time.monotonic() - t, 2))
