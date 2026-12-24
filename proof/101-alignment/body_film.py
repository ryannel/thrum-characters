"""Show where volume and surface area move under the same changing light."""

import subprocess
import numpy as np
from PIL import Image, ImageDraw
from target import SUBJECT
from plates import label, INK, BG, MUTED, MINT, AMBER
from studio import buffer, image, mat


BASE = np.array([0.56, 0.65, 0.71])
HOT = np.array([1.0, 0.112, 0.045])
COLD = np.array([0.015, 0.71, 0.96])


def shade(loss, amount):
    weight = np.clip(abs(loss) * amount, 0.0, 1.0)
    return (
        BASE + (np.where((loss < 0)[:, None], HOT, COLD) - BASE) * weight[:, None]
    ).astype("f")


def report_terms(row, ref):
    table = [
        ("All", list(ref)),
        ("Torso", ["torso"]),
        ("Pelvis", ["pelvis"]),
        ("Thighs", ["left_thigh", "right_thigh"]),
        ("Knees", ["left_knee", "right_knee"]),
    ]
    for name, ids in table:
        rest = sum(ref[k] for k in ids)
        diff = sum(row["parts"][k] for k in ids) - rest
        yield name, diff, 100.0 * diff / rest


class Recorder:
    width, height = 1120, 698

    def __init__(self, root, master, fps, v, t, j, regions, cut, ref, end):
        self.v = v
        self.t = t
        self.cut = cut
        self.ref = ref
        self.end = end
        self.h = j["Head"][1, 1]
        self.master = master
        self.root = root
        self.line = []
        self.proc = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-preset",
                "fast",
                "-crf",
                "15",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(root / "body.mp4"),
            ],
            stdin=subprocess.PIPE,
        )

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise ValueError("Check body preview")

    def add(self, f, p, row, strain, travel):
        w, h = 402, 575
        canvas = Image.new("RGB", (self.width, self.height), BG)
        d = ImageDraw.Draw(canvas)
        theta = 2 * np.pi * (f - 1) / 144.0
        a = 41.0 + 86.0 * np.sin(theta - 0.52)
        light = 50 * np.sin(1.7 * theta - 2.0)
        high = p[:, 1].max()
        span = max(high * 1.12, self.h * 0.95)
        mid = 0.5 * high
        at = [0.0, mid, 8.0]
        labels = [("Volume by region", a), ("Local skin area", a + 102)]
        # Keep the entire performance in each crop, including raised fingers.
        for _, yaw in labels:
            pos = (p - at) @ mat(yaw, -6).T
            span = max(
                span,
                2.13 * np.abs(pos[:, 0]).max() * h / w,
                2.1 * np.abs(pos[:, 1]).max(),
            )
        loss = np.array(
            [row["parts"][key] / self.ref[key] - 1.0 for key in self.cut.names]
        )
        tints = [
            shade(loss, 5.0)[self.cut.tag],
            shade(np.log(np.maximum(strain[:, 2], 1.0e-6)), 1.64),
        ]
        for i, ((title, yaw), tint) in enumerate(zip(labels, tints)):
            buf = buffer(p, self.t, at, span, (w, h), yaw=yaw, pitch=-6)
            img = image(
                buf, light if i == 0 else -light, up=23, base=tint[buf[0]], ao=False
            )
            x = 9 + i * (w + 6)
            canvas.paste(img, (x, 73))
            label(d, (x + 12, 82), title, 17, INK, True)
        label(
            d,
            (19, 17),
            f"{SUBJECT.stem}    /    {self.master}     ·     Skin mechanics",
            24,
            INK,
            True,
        )
        label(
            d,
            (19, 49),
            "Red    contraction         Blue    expansion         Both relative to bind",
            16,
            MUTED,
        )
        label(d, (890, 21), f"Frame     {f:03d}  /  {self.end:03d}", 21, INK, True)
        x = 843
        label(d, (x, 84), "Change in volume", 19, INK, True)
        label(d, (x, 114), "Band               Litres            Percent", 15, MUTED)
        for i, (name, change, value) in enumerate(report_terms(row, self.ref)):
            c = AMBER if value < -3 else MINT if value > 3 else INK
            y = 144 + i * 34
            label(d, (x, y), name, 17, INK)
            label(d, (x + 88, y), f"{change:+.2f}", 17, c)
            label(d, (x + 175, y), f"{value:+.1f}%", 17, c, True)
            if i == 0:
                self.line.append(
                    (
                        x + 1 + int(249 * (f - 1) / (self.end - 1)),
                        383 - round(5.5 * np.clip(value, -11, 11)),
                    )
                )
        label(d, (x, 328), "Total change", 17, INK, True)
        for i in [0, -5, -10]:
            y = 383 - round(5.5 * i)
            d.line([x, y, x + 250, y], fill=(57, 75, 85), width=1)
            label(d, (x, y - 19), f"{i}%", 14, MUTED)
        if len(self.line) > 1:
            d.line(self.line, fill=(56, 215, 198), width=3)
        dot = self.line[-1]
        d.ellipse((dot[0] - 4, dot[1] - 4, dot[0] + 4, dot[1] + 4), fill=INK)
        label(d, (x, 469), "Planted sole drift", 18, INK, True)
        slip = max(a["slip"] for a in row["ground"]["feet"].values())
        label(d, (x, 497), f"{slip:.3f} mm", 19, AMBER if slip > 2.0 else MINT)
        label(d, (x, 547), "Crossing pairs", 18, INK, True)
        pairs = [row["contacts"][k]["pairs"] for k in ["fixed", "live", "sweep"]]
        label(
            d,
            (x, 577),
            "   /   ".join(map(str, pairs)),
            21,
            AMBER if any(pairs) else MINT,
            True,
        )
        label(d, (x, 613), "Fixed   /   live   /   interval", 15, MUTED)
        label(
            d,
            (20, 663),
            "Colours follow the same material patches throughout the take. Muscle activity remains inferred.",
            16,
            MUTED,
        )
        self.proc.stdin.write(canvas.tobytes())
        if f in (1, 43, 70, 100, 145, self.end):
            canvas.save(self.root / f"frame{f}.jpg", quality=95, subsampling=0)
