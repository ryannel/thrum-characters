"""Show the moving context and the differential expression in a common skull frame."""

import numpy as np
from PIL import Image, ImageDraw
from plates import label, INK, MINT, BG, MUTED, AMBER
from studio import mat, buffer, image
from inspect_master import render
from screen100 import reel
from target import SUBJECT

TONE = np.array([0.50, 0.62, 0.72])
BRIGHT = np.array([1.0, 0.51, 0.075])
HOT = np.array([0.82, 0.042, 0.016])


def camera(f, count):
    u = (f - 1) / count
    angle = 2 * np.pi * u
    light = -51 * np.cos(1.7 * angle + 0.38)
    yaw = -49 * np.sin(angle * 1.14 - 0.35)
    pitch = -6 + 12 * np.cos(angle * 1.47 + 0.25)
    return angle, light, yaw, pitch


def optics(stage):
    scale = np.linalg.norm(stage.j["EyeLeft"][0] - stage.j["EyeRight"][0]) / 63.0
    focus = 0.55 * stage.eyes + 0.45 * stage.mouth + [0.0, 4.0 * scale, -27.0 * scale]
    return focus, scale


class Film:
    dims = (1320, 662)

    def __init__(self, stage, out, start, end):
        self.stage = stage
        self.out = out
        self.proc = reel(out / "paired.mp4", self.dims)
        self.start, self.end = start, end
        self.top = stage.j["Head"][1, 1]
        self.focus, self.scale = optics(stage)
        self.keys = {start, end}
        for i, k in enumerate(stage.track):
            if i + 1 < len(stage.track) and k[0] != stage.track[i + 1][0]:
                self.keys.add(i + 1)
        self.trace = []

    def add(self, row, p, t, j, both, residual):
        f = row["frame"]
        angle, light, yaw, pitch = camera(f, len(self.stage.track))
        canvas = Image.new("RGB", self.dims, BG)
        d = ImageDraw.Draw(canvas)
        label(
            d,
            (15, 13),
            SUBJECT.stem + "    /    " + row["action"].replace("+", " + ").title(),
            24,
            INK,
            True,
        )
        label(d, (1040, 15), f"Frame {f:03d}     ·     24 fps", 20, INK, True)
        for x, title in zip(
            [15, 342, 836],
            [
                "Performance",
                "Head in changing light",
                "Effect of body pose on expression",
            ],
        ):
            label(d, (x, 55), title, 18, MUTED)
        at = np.array([0.0, self.top * 0.48, 0.0])
        az = -34 * np.cos(angle * 0.81)
        pos = (p - at) @ mat(az, -6).T
        span = max(
            2.17 * np.abs(pos[:, 0]).max() * 482.0 / 320.0,
            2.10 * np.abs(pos[:, 1]).max(),
        )
        context = render(p, t, self.stage.part, at, span, (320, 482), az, -6, light, 29)
        canvas.paste(context, (10, 88))
        portrait = render(
            both,
            t,
            self.stage.part,
            self.focus,
            self.scale * 260.0,
            (482, 482),
            yaw,
            pitch,
            light,
            26,
        )
        canvas.paste(portrait, (340, 88))
        g = buffer(both, t, self.focus, self.scale * 260.0, (482, 482), yaw, pitch)
        length = np.linalg.norm(residual, axis=1)
        k = length[t].max(1)
        w = np.clip((k - 0.01) / 0.09, 0, 1)
        a = TONE + w[:, None] * (BRIGHT - TONE)
        b = np.clip((k - 0.1) / 0.4, 0, 1)
        a += b[:, None] * (HOT - BRIGHT)
        heat = image(g, light=15, up=24, base=a.astype("f")[g[0]])
        canvas.paste(heat, (832, 88))
        n = sum(a["count"] for a in row["contacts"].values())
        label(
            d, (18, 588), f"Detected crossings    {n}", 17, AMBER if n else MINT, True
        )
        q = row["regions"]
        for x, zone in ((342, "chin"), (506, "lip.R"), (667, "eye")):
            label(d, (x, 588), f"{zone.title()}   {q[zone]['peak']:.3f}", 16, INK, True)
        label(d, (836, 588), "0.01 mm", 17, (150, 186, 215), True)
        label(d, (986, 588), "0.10 mm", 17, AMBER, True)
        label(d, (1148, 588), "0.50+ mm", 17, (250, 113, 89), True)
        label(
            d,
            (16, 624),
            "Peak difference in mm    ·    Facial movement during the take compared with the same commands in isolation. Head rotation removed.",
            17,
            MUTED,
        )
        if f in self.keys:
            canvas.save(self.out / ("frame%d.jpg" % f), quality=94, subsampling=0)
        self.trace.append(f)
        self.proc.stdin.write(np.asarray(canvas).tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() or self.trace != list(range(self.start, self.end + 1)):
            raise ValueError("Check movie frames")
