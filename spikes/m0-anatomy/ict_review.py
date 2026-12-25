"""Reopened clay close-ups and true sagittal sections of both ICT tracks."""

import argparse
import subprocess

import numpy as np
from PIL import Image, ImageDraw

import clay
from ict_source import WORK
from playback import Playback
from study import CLOCK
from trial import ACTORS, TAKES

W, H = 574, 292
INK = (17, 22, 29)
TILE = (25, 32, 40)
WHITE = (230, 235, 239)
GREY = (161, 174, 186)
TEAL = (132, 218, 210)
COLORS = dict(
    Body=WHITE, UpperTeeth=(245, 196, 123), LowerTeeth=(245, 196, 123),
    UpperGums=(173, 129, 83), LowerGums=(173, 129, 83), Tongue=TEAL,
    OralFloor=(132, 157, 213), EyeLeft=TEAL,
)


def text(draw, x, y, label, size, color=WHITE, bold=False, anchor="la"):
    draw.text((x, y), label, font=clay.font(size, bold), fill=color, anchor=anchor)


def segments(v, t, plane):
    """Intersect the evaluated triangle surfaces with one fixed sagittal plane."""
    d = v[:, 0]-plane
    keep = (d[t].min(axis=1) < 0.) & (d[t].max(axis=1) >= 0.)
    a = t[keep]
    b = a[:, [1, 2, 0]]
    cross = (d[a] < 0) != (d[b] < 0)
    i, j = a[cross], b[cross]
    u = d[i]/(d[i]-d[j])
    p = v[i, 1:] + u[:, None]*(v[j, 1:]-v[i, 1:])
    return p.reshape(-1, 2, 2)


def section(stream, frame, ocular):
    pos = stream.pos(frame)
    if ocular:
        center = stream.eyes["EyeLeft"] + [.001, -6., 0.]
        span, width = 64., 5.
    else:
        # Source material point 18074 is on the left central incisor. Offset
        # by a micron to avoid the coincident triangle fan at the cutting edge.
        # A fixed field includes the whole roof, posterior lining and both
        # incisal roots even at maximum opening on the larger head.
        center = stream.parts["UpperTeeth"][0][18074-17039] + [.001, 42., -6.5]
        span, width = 168., 10.
    ss = 3
    scale = W*ss/span
    image = Image.new("RGB", (W*ss, H*ss), TILE)
    draw = ImageDraw.Draw(image)
    for k, color in COLORS.items():
        if k != "Body" and k.startswith("Eye") != ocular:
            continue
        yz = segments(pos[k], stream.parts[k][1], center[0])
        coords = (yz-center[1:])*[scale, -scale] + [W*ss/2, H*ss/2]
        for x0, y0, x1, y1 in coords.reshape(-1, 4):
            draw.line((x0, y0, x1, y1), color, width=5)
    x = (W-15)*ss
    y = (H-16)*ss
    draw.line((x-width*scale, y, x, y), GREY, width=ss)
    text(draw, x, y-5*ss, f"{int(width)} mm", 11*ss, GREY, anchor="rs")
    return image.resize((W, H), Image.Resampling.LANCZOS)


def plate(streams, frame, quality=1):
    record = streams[0].frames[frame]
    take, phase = record["transition"], record["t"]
    ocular = take == 4
    canvas = Image.new("RGB", (1200, 736), INK)
    draw = ImageDraw.Draw(canvas)
    text(draw, 20, 13, "ICT   /   LIGHT", 15, TEAL, True)
    text(draw, 179, 10, f"{take:02d}    {TAKES[take-1]}", 21, WHITE, True)
    text(draw, 1178, 15, f"BLENDER RELOAD     {frame:03d} / 365      60 Hz", 14, GREY, True, "ra")
    angle = -61 + 122*phase
    for i, stream in enumerate(streams):
        x = 20 + i*(W+12)
        text(draw, x, 48, stream.info["actor"].title(), 18, WHITE, True)
        text(draw, x+W-8, 51, "LEFT EYE" if ocular else "MOUTH", 13, GREY, True, "ra")
        center = (stream.eyes["EyeLeft"]+[0., -8., -2.] if ocular
                  else stream.landmarks["stomion"]+[0., 0., -6.])
        tile = clay.render(stream.scene(frame, rays=18 if quality == 2 else 8),
                           w=W, h=H, az=0, el=0, center=center, light=angle,
                           span=56 if ocular else 96, ss=quality, samples=14)
        canvas.paste(tile, (x, 76))
        canvas.paste(section(stream, frame, ocular), (x, 374))
    label = "Through the left globe" if ocular else "Through the left central incisor"
    text(draw, 20, 684, label, 16, WHITE, True)
    keys = [("Body", "Lining and skin"), ("EyeLeft", "Globe")] if ocular else [
        ("Body", "Lining and skin"), ("UpperTeeth", "Teeth"), ("UpperGums", "Gums"),
        ("Tongue", "Tongue"), ("OralFloor", "Oral floor")]
    x = 455
    for key, name in keys:
        draw.line((x, 694, x+21, 694), COLORS[key], width=3)
        text(draw, x+29, 686, name, 14, GREY)
        x += 172 if key == "Body" else 121
    draw.line((20, 719, 1180, 719), TILE, width=3)
    draw.line((20, 719, 20+1160*phase, 719), TEAL, width=3)
    return canvas


def sheet(stream):
    poses = [(1, "Smile"), (61, "AA"), (62, "OO"), (122, "Seal"), (183, "FF"), (245, "/l/")]
    w, h = 330, 188
    canvas = Image.new("RGB", (1500, 1316), INK)
    draw = ImageDraw.Draw(canvas)
    text(draw, 22, 18, stream.info["actor"].title() + "     /     ICT Light", 23, WHITE, True)
    text(draw, 1473, 23, "BLENDER RELOAD     •     ORAL DETAIL", 15, TEAL, True, "ra")
    for j, camera in enumerate(clay.CAMERAS):
        text(draw, 146+j*(w+4), 71, camera, 16, GREY, True)
    center = stream.landmarks["stomion"]+[0., 0., -6.]
    for i, (frame, pose) in enumerate(poses):
        y = 100+i*(h+6)
        text(draw, 21, y+68, pose, 21, WHITE, True)
        text(draw, 21, y+98, f"Frame {frame}", 14, GREY)
        geo = stream.scene(frame, rays=22)
        for j, (az, el) in enumerate(clay.CAMERAS.values()):
            view = clay.render(geo, w=w, h=h, az=az, el=el, center=center, light=-47 if i%2 else 47,
                               ss=2, span=89., samples=24)
            canvas.paste(view, (146+j*(w+4), y))
    text(draw, 21, 1280, "All views use an 89 mm horizontal span. The raking light alternates between rows.",
         15, GREY)
    canvas.save(WORK / f"{stream.info['actor']}-oral-review.png")


def compare_tissue(stream):
    """Isolate tissue changes using the same final normals, light and camera."""
    actor = stream.info["actor"]
    path = WORK / "before-roll" / f"{actor}.npz"
    if not path.is_file():
        return
    with np.load(path, allow_pickle=False) as archive:
        old = {k:archive[k] for k in archive.files}
    canvas = Image.new("RGB", (1188, 920), INK)
    draw = ImageDraw.Draw(canvas)
    text(draw, 18, 14, actor.title() + "     /     ICT vowel tissue", 23, WHITE, True)
    text(draw, 1170, 20, "SAME NORMALS AND LIGHT IN BOTH ROWS", 14, TEAL, True, "ra")
    shots = [(61, 22, -6, -24, "AA"), (62, -37, 0, 42, "OO"),
             (62, 0, 0, -49, "OO front"), (62, 90, 0, -49, "OO profile")]
    w, h = 286, 356
    for j, (frame, az, el, key, label) in enumerate(shots):
        x = 16 + j*(w+4)
        text(draw, x, 55, label, 17, GREY, True)
        for i, stage in enumerate(("Earlier tissue", "Vowel roll")):
            y = 81 + i*(h+42)
            if not j:
                text(draw, 16, y, stage, 16, WHITE, True)
            if not i:
                index, = np.flatnonzero(old["frames"] == frame)
                pos = {k:old[k][index] for k in stream.parts}
                data = clay.occluded(clay.assemble(stream.parts, pos), 48)
            else:
                data = stream.scene(frame, rays=48)
            tile = clay.render(data, az, el, key, w=w, h=h, span=72,
                               center=stream.landmarks["stomion"]+[0., 3., -7.],
                               ss=2, samples=42)
            canvas.paste(tile, (x, y+26))
    text(draw, 16, 888, "Reopened Blender poses     /     Frames 61 and 62     /     72 mm horizontal span",
         15, GREY)
    canvas.save(WORK / f"{actor}-vowel-tissue.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stills-only", action="store_true")
    args = parser.parse_args()
    streams = [Playback("ict", actor) for actor in ACTORS]
    for stream in streams:
        sheet(stream)
        compare_tissue(stream)
    for frame in (61, 62, 122, 183, 214, 245):
        plate(streams, frame, 2).save(WORK / f"section-{frame}.png")
    if args.stills_only:
        return
    path = WORK / "sections.mp4"
    draft = WORK / "sections.rendering.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1200x736", "-r", "60", "-i", "-", "-an", "-c:v", "libx264", "-threads", "3",
           "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart", str(draft)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for i, (start, end) in enumerate(CLOCK, 1):
            for frame in range(start, end+1):
                encoder.stdin.write(plate(streams, frame).tobytes())
            print("ICT sections", i, flush=True)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"Could not encode {path}")
    draft.replace(path)


if __name__ == "__main__":
    main()
