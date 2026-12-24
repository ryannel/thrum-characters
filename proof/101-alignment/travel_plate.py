"""Anatomical travel, camera support and strain on the same rest chart."""

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance
from inspection.markers import norm
from plates import label, clay, patch, BG, INK, AMBER, MUTED, MINT

W = 440
H = 506
RED = (249, 115, 98)
BLUE = (103, 188, 253)
SILVER = (133, 147, 160)


def portrait(im, box, gain=1.0):
    return ImageEnhance.Brightness(
        im.crop(box).resize((W, H), Image.Resampling.LANCZOS)
    ).enhance(gain)


def site(p, box):
    return (p + 0.5 - np.array(box[:2])) * [
        W / (box[2] - box[0]),
        H / (box[3] - box[1]),
    ] - 0.5


def overlay(p, images, s, f, count, actor, tag):
    a = patch(p)
    before = Image.fromarray(p.rest)
    after = Image.fromarray(p.live)
    model = clay(images[1], p.plane.step, light=43)
    location = site(s.marks.xy, a)
    ref = site(s.marks.xy + s.marks.travel / p.plane.step, a)
    mesh = site(s.marks.xy + f.motion / p.plane.step, a)
    ok = s.basis.valid
    visible = f.visible
    conflict = count[:, 0] > 0
    second = (count[:, 1] > 0) & ~conflict
    err = norm(s.marks.travel - f.motion)

    def marks(im, dest, color):
        out = portrait(im, a, 0.64)
        d = ImageDraw.Draw(out)
        skip = np.zeros((H // 11 + 1, W // 11 + 1), bool)
        for i in np.argsort(-norm(s.marks.travel)):
            if not ok[i] or (dest is mesh and not visible[i]):
                continue
            u, v = location[i]
            if not (0 <= u < W and 0 <= v < H) or skip[int(v // 11), int(u // 11)]:
                continue
            skip[int(v // 11), int(u // 11)] = True
            x, y = dest[i]
            if dest is location:
                c = RED if conflict[i] else MINT if second[i] else SILVER
                d.ellipse((u - 2, v - 2, u + 2, v + 2), fill=c, outline=BG)
            else:
                radius = 2 if norm(dest[i] - location[i]) > 3 else 1.1
                d.line([(u, v), (x, y)], fill=BG, width=3)
                d.line([(u, v), (x, y)], fill=color, width=1)
                d.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        return out

    def board(items, titles, message):
        out = Image.new("RGB", (W * 3 + 26, H + 160), BG)
        d = ImageDraw.Draw(out)
        label(
            d,
            (10, 12),
            f"{actor}    /    {p.name.title()}    ·    {p.bearing}",
            25,
            INK,
            True,
        )
        label(d, (W * 2 + 21, 19), tag, 19, MUTED)
        for j, (im, title) in enumerate(zip(items, titles)):
            x = 7 + (W + 6) * j
            label(d, (x + 4, 58), title, 18, INK, True)
            out.paste(im, (x, 88))
        for i, line in enumerate(message):
            label(d, (10, 100 + H + 24 * i), line, 16, INK if i == 0 else MUTED)
        return out

    main = board(
        [
            marks(before, location, INK),
            marks(after, ref, MINT),
            marks(model, mesh, AMBER),
        ],
        [
            "Rest    ·    Camera support",
            "Photo    ·    Measured travel",
            "Sculpt    ·    Same starting points",
        ],
        [
            "Rest sites      Green   a second view agrees on one component       Red   conflict       Grey   no partner",
            f"Visible on reopened sculpt   {visible.sum():,} of {ok.sum():,} sites in the full frame.    Travel is shown at actual scale. Lines are thinned for display.",
        ],
    )

    def chords(disp, show):
        img = portrait(before, a, 0.45)
        d = ImageDraw.Draw(img)
        for pos in np.argsort(abs(disp)):
            if not show[pos]:
                continue
            i, j, _ = s.links[pos]
            line = [tuple(location[i]), tuple(location[j])]
            if abs(disp[pos]) < 4.0:
                d.line(line, fill=SILVER, width=1)
            else:
                d.line(
                    line,
                    fill=BLUE if disp[pos] < 0 else AMBER,
                    width=3 if abs(disp[pos]) > 12 else 2,
                )
        return img

    i, j, _ = s.links.T
    valid = s.support[i] & s.support[j] & (s.disagreement < 5.0)
    seen = visible[i] & visible[j]
    img = portrait(before, a, 0.43)
    d = ImageDraw.Draw(img)
    for k in np.argsort(err):
        if not visible[k]:
            continue
        x, y = location[k]
        radius = 3.1 if err[k] > 2 else 1.75
        d.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=RED if err[k] > 2 else AMBER if err[k] > 1 else MINT,
        )
    detail = board(
        [chords(s.stretch, valid), chords(f.stretch, valid & seen), img],
        [
            "Photo + estimated depth    ·    Strain",
            "Sculpt    ·    3D strain",
            "Projected travel error",
        ],
        [
            "Length change on the rest chart      Blue   shorter       Gold   longer       Grey   within 4%       Blank   unmeasured",
            "Travel error      Green   within 1 mm       Gold   1 to 2 mm       Red   above 2 mm        Check the strength of the source before fitting.",
        ],
    )
    return main, detail
