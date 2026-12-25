"""Matched clay comparisons from evaluated Blender poses. No image inputs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import time

import bpy
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from body.clay import draw, modesty
from body.inputs import CANDIDATES, HEIGHT, OUT
from body.motion import FRAME, FPS, LAST
from body.replay import Replay, vertices

LABEL = ("MHR  /  LOD 0", "SOMA-X", "Blender Studio", "HM08  /  MPFB")
ACTION = dict(rise="Chair rise", reach="Overhead reach", twist="Forearm rotation", walk="Walking", sit="Seated compression")
DETAIL = dict(rise="knee", reach="posterior", twist="hand", walk="stride", sit="hip")
CLOSEUPS = {
    "collar": ("Collarbone", 83, 12, 12, .29, -.061, -.020, .0),
    "shoulder": ("Shoulder", 122, 34, 8, .22, -.009, -.002, .0),
    "posterior": ("Posterior shoulder", 122, 154, 1, .237, -.020, -.017, .0),
    "forearm": ("Forearm", 183, 66, 26, .300, .0, -.049, .0),
    "hand": ("Hand", 153, 71, 8, .151, .0, .0, .0),
    "hip": ("Hip", 299, 91, 4, .305, .0, -.014, .022),
    "knee": ("Knee", 1, 53, -3, .235, .0, -.024, -.036),
    "stride": ("Weight transfer", 201, 49, 0, .34, .0, .0, .0),
}
PAPER = (15, 19, 24)
INK = (231, 234, 237)
ACCENT = (127, 214, 209)
DIM = (168, 179, 193)
W = 384
GAP = 6
M = 16
FULL = W * 4 + GAP * 3 + M * 2


@lru_cache(maxsize=32)
def font(size, index=5):
    return ImageFont.truetype("/System/Library/Fonts/Avenir Next.ttc", size, index=index)


def panel(build, heading, rows, legend):
    height = 106 + sum(40 + cells[0].height for _, cells in rows) + 46
    page = Image.new("RGB", (FULL, height), PAPER)
    p = ImageDraw.Draw(page)
    p.text((M, 12), "M0–B     /     BODY FOUNDATIONS", fill=ACCENT, font=font(14, 2))
    p.text((M, 33), heading, fill=INK, font=font(26, 2))
    p.text((FULL - M, 48), f"{build.upper()}     /     {100 * HEIGHT[build]:.0f} CM",
           fill=INK, anchor="rm", font=font(17, 2))
    for i, label in enumerate(LABEL):
        x = M + (W + GAP) * i
        p.text((x, 76), label, fill=INK, font=font(18, 2))
        p.text((x + W - 33, 78), ("73,639 v", "18,056 v", "10,582 v", "13,380 v")[i],
               fill=DIM, font=font(15), anchor="ra")
    y = 106
    for label, cells in rows:
        p.line((M, y, FULL - M, y), fill=(52, 62, 71))
        p.text((M, y + 9), label, fill=ACCENT, font=font(16, 5))
        y += 40
        for i, cell in enumerate(cells):
            page.paste(cell, (M + i * (W + GAP), y))
        y += cells[0].height
    p.text((M, y + 10), legend, fill=DIM, font=font(15))
    return page


def chair(seat):
    # A neutral proof prop, separate from Body and its watertightness check.
    w, d, z, y = (seat[k] for k in ("half_width", "half_depth", "z", "height"))
    points, t = [], []

    def box(center, half):
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half + center
        for face in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                     (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
            i = len(points)
            points.extend(corners[list(face)])
            t.extend(([i, i + 1, i + 2], [i + 2, i + 3, i]))

    # A chamfer on the proof stool keeps the front edge clear of the long
    # thigh quads where pressure rolls off. Its flat contact area is unchanged
    # beneath the sit bones. Verify this exact prop against the played body.
    cross = [(z - d, y), (z + d - .040, y), (z + d, y - .010),
             (z + d, y - .026), (z - d, y - .026)]
    for sign in (-1, 1):
        i = len(points)
        points.extend([[sign * w, cy, cz] for cz, cy in cross])
        for j in range(1, 4):
            tri = [i, i + j, i + j + 1]
            t.append(tri if sign > 0 else tri[::-1])
    for j in range(5):
        i = len(points)
        p, q = j, (j + 1) % 5
        points.extend([points[k] for k in (p, q, q + 5, p + 5)])
        t.extend(([i, i + 1, i + 2], [i + 2, i + 3, i]))
    for sign in (-1, 1):
        for depth in (-1, 1):
            box([sign * (w - .023), (y - .026) / 2, z + depth * (d - .023)],
                [.013, (y - .026) / 2, .013])
        box([sign * (w - .023), y + d, z - d], [.013, d, .013])
    box([0, y + 1.77 * d, z - d], [w, .24 * d, .014])
    return np.asarray(points), np.asarray(t, dtype=np.int32)


@dataclass
class Pose:
    v: np.ndarray
    t: np.ndarray
    mask: np.ndarray
    arm: np.ndarray
    pivots: dict
    h: float
    seat: dict

    def render(self, size, center, span, yaw, pitch, light, samples=2, with_seat=False, hand=False):
        v, t, mask = self.v, self.t, self.mask
        if with_seat:
            prop, tri = chair(self.seat)
            t = np.vstack((t, tri + len(v)))
            v = np.vstack((v, prop))
            mask = np.r_[mask, np.full(len(prop), 1.)]
        if hand:
            t = t[(self.arm[t] > .5).any(1)]
        return draw(v, t, mask, size=size, center=np.array(center), span=span,
                    yaw=yaw, pitch=pitch, light=light, samples=samples)

    def closeup(self, key, light, size=(W, 360), samples=2):
        _, _, yaw, pitch, scale, dx, dy, dz = CLOSEUPS[key]
        j = self.pivots
        if key in ("collar", "posterior", "shoulder"):
            center = j["LeftArm"]
        elif key == "hip":
            center = j["Hips"]
        elif key == "hand":
            center = j["LeftHand"] * .39 + j["LeftHandMiddle2"] * .61
        elif key == "forearm":
            center = j["LeftHand"] * .74 + j["LeftForeArm"] * .26
        else:
            center = j["LeftLeg"]
        return self.render(size, center + self.h * np.array([dx, dy, dz]), scale * self.h, yaw, pitch, light,
                           samples=samples, with_seat=key in ("hip", "knee"), hand=key in ("hand", "forearm"))

    def full(self, label, u, light, samples=2):
        yaw, pitch, scale, yc, zc = {
            "rise": (65 - 22 * u, 4, 1.095, .50, -.085),
            "reach": (-30 + 51 * u, 5, 1.44, .605, .0),
            "twist": (23 + 45 * u, 4, 1.095, .50, .052),
            "walk": (24 + 39 * u, 4, 1.095, .485, (2 * u - .5) * .264),
            "sit": (73 + 34 * u, 4, 1.095, .50, -.085),
        }[label]
        return self.render((W, 416), [0., yc * self.h, zc * self.h], scale * self.h,
                           yaw, pitch, light, samples=samples, with_seat=label in ("rise", "sit"))


def opened(build, movie, subdivide=True):
    base = {}
    detail = {}
    for c in CANDIDATES:
        replay = Replay(f"{c}_{build}")
        mask = modesty(replay.rig).astype(np.float32)
        ids = [i for i, n in enumerate(replay.rig.names) if n.startswith(("LeftHand", "LeftArm", "LeftForeArm"))]
        arm = replay.rig.weights[:, ids].sum(1).astype(np.float32)
        frames = {fr for _, fr, *_ in CLOSEUPS.values()}
        frames.update(i + k for i in FRAME.values() for k in (0, 30, 60))
        if movie:
            frames = range(1, LAST + 1)
        for fr in sorted(frames):
            p = replay.evaluate(fr).astype(np.float32)
            sample = Pose(p, replay.tri, mask, arm, replay.pivots(), replay.rig.h, replay.seat)
            base.setdefault(fr, []).append(sample)
        if not subdivide:
            continue
        # One and only one post-pose Blender Catmull–Clark evaluation. Do not
        # change the comparison rig, geometry gates or shipping topology.
        for key, values in (("TrialCover", mask), ("TrialArm", arm)):
            attribute = replay.body.data.attributes.new(key, "FLOAT", "POINT")
            attribute.data.foreach_set("value", values)
        modifier = replay.body.modifiers.new("Inspection", "SUBSURF")
        modifier.levels = 1
        modifier.render_levels = 1
        modifier.subdivision_type = "CATMULL_CLARK"
        for key, (_, fr, *_) in CLOSEUPS.items():
            bpy.context.scene.frame_set(fr)
            obj = replay.body.evaluated_get(bpy.context.evaluated_depsgraph_get())
            mesh = obj.data
            smooth = vertices(mesh)
            smooth_mask = np.empty(len(smooth), dtype=np.float32)
            mesh.attributes["TrialCover"].data.foreach_get("value", smooth_mask)
            smooth_arm = np.empty_like(smooth_mask)
            mesh.attributes["TrialArm"].data.foreach_get("value", smooth_arm)
            t = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", t.ravel())
            high = Pose(smooth, t, smooth_mask, smooth_arm, replay.pivots(), replay.rig.h, replay.seat)
            detail.setdefault(key, []).append(high.closeup(key, -55))
        print("Read", replay.name, len(frames), "frames", flush=True)
    return base, detail


def sheets(build, poses, detail):
    for key, (title, fr, *_) in CLOSEUPS.items():
        native = [p.closeup(key, -55) for p in poses[fr]]
        reverse = [p.closeup(key, 55) for p in poses[fr]]
        rows = [("Cage   /   left rake", native), ("One Catmull–Clark level after skin   /   left rake", detail[key]),
                ("Cage   /   right rake", reverse)]
        doc = panel(build, f"{title}     ·     frame {fr:03d}", rows,
                    "Matched orthographic views. Hand and forearm crops isolate the left arm. Grey coverage is for review only.")
        doc.save(OUT / f"{build}_{key}.jpg", quality=96, subsampling=0)
    for name, angles in (("front", (0, 38, 90)), ("back", (146, 180, 235))):
        rows = []
        for i, yaw in enumerate(angles):
            cells = [p.render((W, 446), [0, .50 * p.h, .025 * p.h], 1.08 * p.h, yaw, 2, -58 + i * 58)
                     for p in poses[61]]
            rows.append((f"{yaw}°   /   standing", cells))
        page = panel(build, "Turnaround     ·     frame 061", rows,
                     "Reopened cages. Matched scale, smooth normals and moving light. Darker clay marks the review top and shorts.")
        page.save(OUT / f"{build}_{name}.jpg", quality=96, subsampling=0)
    for clip, start in FRAME.items():
        rows = []
        for k in (0, 30, 60):
            cells = [p.full(clip, k / FPS, -61 + 2 * k) for p in poses[start + k]]
            rows.append((f"Frame {start+k:03d}    /    {k / FPS:.1f} s", cells))
        page = panel(build, ACTION[clip], rows,
                     "60 Hz   /   One shared 70-joint hierarchy per build. Each column keeps its original body topology.")
        page.save(OUT / f"{build}_{clip}_poses.jpg", quality=96, subsampling=0)


def motion(build, poses):
    clock = time.monotonic()
    for clip, start in FRAME.items():
        for k in range(FPS + 1):
            u = k / FPS
            # Keep the forward hand out of the shoulder crop at half reach,
            # and the cast shadow of the back rail off the seated contact.
            side = (-65 if clip != "sit" else 65) * np.cos(np.pi * u)
            main = [p.full(clip, u, side) for p in poses[start + k]]
            key = DETAIL[clip]
            rake = -65 * np.cos(np.pi * u**2) if clip == "rise" else side
            close = [p.closeup(key, rake, size=(W, 328)) for p in poses[start + k]]
            yield panel(build, ACTION[clip],
                        [(f"Frame {start+k:03d}    /    {u:.2f} s", main), (CLOSEUPS[key][0], close)],
                        "Reopened Blender cages   /   60 Hz   /   Moving key light   /   Darker clay marks review coverage.")
        print(build, clip, f"{time.monotonic()-clock:.1f} s", flush=True)


def turntable(build, poses):
    pairs = (("collar", "shoulder"), ("posterior", "stride"), ("forearm", "hand"), ("hip", "knee"))
    clock = time.monotonic()
    for i, pair in enumerate(pairs):
        for k in range(FPS):
            yaw = 360 * (i + k / FPS) / len(pairs)
            light = -62 * np.cos(np.pi * (i + k / FPS))
            main = [p.render((W, 416), [0, .50 * p.h, .025 * p.h], 1.08 * p.h, yaw, 2, light)
                    for p in poses[61]]
            rows = [(f"{yaw:05.1f}°    /    standing    /    frame 061", main)]
            for key in pair:
                label, fr, *_ = CLOSEUPS[key]
                rows.append((f"{label}    /    frame {fr:03d}",
                             [p.closeup(key, light, size=(W, 280)) for p in poses[fr]]))
            yield panel(build, "Turnaround     ·     moving rake", rows,
                        "Fixed poses from the reopened cages. Hand and forearm views isolate the left arm.")
        print(build, pair, f"{time.monotonic()-clock:.1f} s", flush=True)


def encode(destination, pages):
    proc = None
    try:
        for page in pages:
            if proc is None:
                proc = subprocess.Popen(
                    ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                     "-s", f"{page.width}x{page.height}", "-r", str(FPS), "-i", "-", "-an",
                     "-vcodec", "libx264", "-threads", "3", "-pix_fmt", "yuv420p",
                     "-crf", "16", "-preset", "fast", "-movflags", "+faststart", str(destination)],
                    stdin=subprocess.PIPE)
            proc.stdin.write(page.tobytes())
    finally:
        if proc is not None:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Movie encoding failed")


def render(build, with_movie, spin, emit_sheets):
    poses, detail = opened(build, with_movie, emit_sheets)
    if emit_sheets:
        sheets(build, poses, detail)
    if with_movie:
        encode(OUT / f"{build}_motion.mp4", motion(build, poses))
    if spin:
        encode(OUT / f"{build}_turntable.mp4", turntable(build, poses))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build", choices=HEIGHT, nargs="+", default=HEIGHT)
    cli.add_argument("--movie", action="store_true")
    cli.add_argument("--spin", action="store_true")
    cli.add_argument("--sheets", action="store_true")
    args = cli.parse_args()
    for b in args.build:
        render(b, args.movie, args.spin, args.sheets or not (args.movie or args.spin))
