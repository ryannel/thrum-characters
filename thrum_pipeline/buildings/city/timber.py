"""Street-only infill kit for measured irregular timber-framed shop rows."""

import math
import re
from .plan import Plan
from .geometry import rectangle
from .facade import shop
from ..surfaces import MATERIALS


class TimberPlan(Plan):
    @property
    def levels(self):
        return [0.12, self.lot["band"]]

    @property
    def height(self):
        return self.lot["eave"]

    @property
    def polygon(self):
        return [[0, 0], [self.w, 0], [self.w, self.depth], [0, self.depth]]

    @property
    def tower_width(self):
        return (
            (self.w - self.lot["gable"]["span"]) * 0.5 if self.lot.get("towers") else 0
        )

    @property
    def top(self):
        g = self.lot["gable"]
        if self.tower_width:
            return max(g["apex"], self.height + 3.45)
        return g["apex"] if g else self.height + 2.03

    def validate(self):
        a = self.lot
        if (
            not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,18}", self.id)
            or self.id == "Road"
        ):
            raise ValueError("Invalid lot ID")
        if self.mode != "shell" or not 4.1 <= self.w <= 14 or not 8 <= self.depth <= 18:
            raise ValueError("Check shell width and depth")
        if not 3.5 <= a["band"] <= 4.54 or not a["band"] + 2 <= self.height <= 10:
            raise ValueError("Check shop datum and eave")
        if a["shop"] not in (
            "Tea",
            "General",
            "Bakery",
            "Draper",
            "Produce",
            "Books",
        ) or a["paint"] not in (
            "Pine",
            "Marine",
            "Olive",
            "Claret",
            "Oxide",
            "Plum",
            "Navy",
        ):
            raise ValueError("Use an existing paint and a shop kit")
        if (
            not re.fullmatch(r"[A-Za-z0-9 &'.-]{1,48}", a["label"])
            or not a["label"].strip()
        ):
            raise ValueError("Use a short shop sign")
        if a.get("dormers", 0) not in (0, 1, 2):
            raise ValueError("Use zero, one or two dormers")
        g = a["gable"]
        if g:
            if not (
                self.height + 0.65 < g["apex"] < 15
                and self.w * 0.48 <= g["span"] <= self.w
                and self.w * 0.31 <= g["center"] <= self.w * 0.69
            ):
                raise ValueError("Implausible gable")
            if a.get("towers") and self.tower_width < 1.53:
                raise ValueError("Tower frontage too narrow")
        elif a.get("towers") or a.get("attic"):
            raise ValueError("Missing gable")
        if any(not (0 < x < self.w and 0.05 < b < 0.36) for x, b in a["posts"]):
            raise ValueError("Invalid upright")
        if any(not (a["band"] < z < self.top) for z in a["rails"]):
            raise ValueError("Invalid cross beam")
        stop = 0.02
        if len(a["floors"]) != 1 or not a["floors"][0]:
            raise ValueError("Identify the upper openings")
        for u, z, b, h in sorted(a["floors"][0]):
            if not (
                0.37 < b < 4.2
                and 0.5 < h < 3.2
                and u - b * 0.5 > stop
                and u + b * 0.5 < self.w - 0.05
                and z > a["band"] + 0.17
                and z + h < self.height - 0.06
            ):
                raise ValueError(
                    f"{self.id} sash conflicts with the eave or adjoining pane"
                )
            stop = u + b * 0.5 + 0.032
        if a["attic"]:
            u, z, b, h = a["attic"]
            if not (
                b > 0.31
                and h > 0.2
                and z > max(v + t for _, v, _, t in a["floors"][0]) + 0.14
                and 0 < u - 0.5 * b < u + 0.5 * b < self.w
                and z + h
                < min(profile(self, u - 0.5 * b), profile(self, u + 0.5 * b)) - 0.05
            ):
                raise ValueError("Attic light exceeds roof slope")


def plans(survey, style, full=()):
    from .shopfit import validate

    if full:
        raise ValueError("This timber kit currently supports exterior lots")
    result = []
    x = 0
    for lot, art in zip(survey["lots"], style["lots"], strict=True):
        if set(art) - {
            "label",
            "paint",
            "shop",
            "depth",
            "dormers",
            "towers",
            "stacks",
            "extras",
        }:
            raise ValueError("Unexpected timber kit style")
        p = TimberPlan(
            {**lot, **art, "family": "timber", "finish": "Brick"}, round(x, 3), "shell"
        )
        p.validate()
        validate(p.lot)
        result.append(p)
        x += p.w
    if not result or len({p.id for p in result}) != len(result):
        raise ValueError("Empty or repeated lots")
    return result


def profile(p, x):
    g = p.lot["gable"]
    if not g:
        return p.height
    peak = g["center"]
    edge = p.tower_width if x < peak else p.w - p.tower_width
    return p.height + (g["apex"] - p.height) * max(
        0, 1 - abs(x - peak) / abs(peak - edge)
    )


def casement(s, box, y=0):
    x, z, w, h = box
    s.select("Glass")
    s.panel("Glazing", x - w / 2, x + w / 2, y + 0.136, z, z + h)
    s.windows.append(
        dict(
            center=s.world(x, y + 0.136, z + h / 2),
            width=w,
            height=h,
            layer=s.level,
            node=s.key,
            front=True,
        )
    )
    s.select("InteriorDepth")
    s.box("Ink", x, y + 0.743, z + h / 2, w + 0.096, 0.049, h + 0.108)
    for sign in (-1, 1):
        a = x + sign * (w / 2 - 0.022)
        s.box("Shadow", a, y + 0.43, z + h / 2, 0.045, 0.591, h)
        s.box(
            "Curtain",
            x + sign * w * 0.397,
            y + 0.441,
            z + h / 2,
            w * 0.16,
            0.088,
            h + 0.03,
        )
        for k in range(3):
            s.rod(
                "Linen",
                (a - sign * (0.022 + 0.043 * k), y + 0.38, z + 0.015),
                (a - sign * (0.022 + 0.043 * k), y + 0.38, z + h - 0.03),
                0.028,
                8,
            )
    for v in (z, z + h):
        s.box("Ink", x, y + 0.416, v, w, 0.654, 0.044)
    s.select("Casements", 0.003)
    panes = max(1, round(w / 0.546))
    for j in range(panes + 1):
        s.box(
            "Ivory",
            x - w / 2 + 0.033 + (w - 0.066) * j / panes,
            y + 0.091,
            z + h / 2,
            0.057,
            0.086,
            h,
        )
    for v in [z + 0.03, z + h - 0.03] + ([z + h * 0.644] if h > 1.08 else []):
        s.box("Ivory", x, y + 0.085, v, w, 0.088, 0.062)
    s.box("Ink", x, y - 0.018, z - 0.044, w + 0.143, 0.242, 0.088)
    for sign in (-1, 1):
        s.box(
            "Ebony",
            x + sign * (w + 0.04) * 0.5,
            y - 0.018,
            z + h / 2,
            0.058,
            0.103,
            h + 0.077,
        )


def timbers(s):
    p = s.plan
    s.level = "F1"
    w, z, e = p.w, p.levels[1], p.height
    g = p.lot["gable"]
    left = p.tower_width
    right = w - left
    openings = p.lot["floors"][0] + ([p.lot["attic"]] if p.lot["attic"] else [])
    panel = rectangle(0, w, z, e)
    if g:
        panel = (
            panel[:3]
            + ([(right, e)] if left else [])
            + [(g["center"], g["apex"])]
            + ([(left, e)] if left else [])
            + [panel[-1]]
        )
    s.select("Infill")
    s.prism(
        "Infill",
        panel,
        0,
        0.264,
        [rectangle(x - b / 2, x + b / 2, v, v + h) for x, v, b, h in openings],
    )
    for box in openings:
        casement(s, box)
    s.select("Frame")
    for x, b in p.lot["posts"] + [[0.086, 0.164], [w - 0.086, 0.164]]:
        top = profile(p, x)
        v = z + 0.091
        for u, t, a, h in sorted(openings, key=lambda q: q[1]):
            if abs(u - x) < a * 0.5 + b * 0.39:
                if t - v > 0.05:
                    s.box("Ebony", x, -0.053, (t + v) * 0.5, b, 0.126, t - v)
                v = t + h
        if top - v > 0.025:
            s.box("Ebony", x, -0.053, (top + v) * 0.5, b, 0.126, top - v)
    rails = [z + 0.119, e - 0.072, *p.lot["rails"]]
    if left:
        rails.extend([z + 2.91, z + 3.734])
    for v in rails:
        if v > e or any(t + 0.01 < v < t + h - 0.01 for _, t, _, h in openings):
            continue
        s.box("Ebony", w / 2, -0.08, v, w - 0.006, 0.119, 0.157)
    for x, v, a, h in openings:
        s.box("Ebony", x, -0.069, v + h + 0.043, a + 0.121, 0.147, 0.105)
    if g:
        roofline(s, left, right, g, e)
    cap = max(v + h for _, v, _, h in p.lot["floors"][0])
    if e - cap > 0.56:
        for x, v, a, h in p.lot["floors"][0]:
            if a < 0.81:
                continue
            n = round(a / 0.54)
            top = min(e - 0.14, cap + 0.864)
            s.select("CarvedPickets")
            s.box("Ebony", x, -0.071, top, a + 0.16, 0.167, 0.112)
            for k in range(n):
                u = x + a * ((k + 0.5) / n - 0.5)
                s.box("Ebony", u, -0.069, (cap + top) * 0.5, 0.092, 0.151, top - cap)
                s.rod(
                    "Ebony",
                    (u, -0.153, top - 0.134),
                    (u, -0.038, top - 0.134),
                    0.108,
                    12,
                )


def roofline(s, left, right, g, e):
    cx = g["center"]
    z = g["apex"]
    detail = s.plan.lot["attic"]
    s.select("Gable")
    for x in [left, right]:
        s.bar("Ebony", (x, e), (cx, z), -0.106, 0.248, 0.278)
        s.bar("Oxide", (x, e + 0.129), (cx, z + 0.129), -0.151, 0.066, 0.235)
    if detail:
        x, t, w, h = detail
        for sign in (-1, 1):
            u = x + sign * (w * 0.5 + 0.068)
            s.box("Ebony", u, -0.072, t + h / 2, 0.132, 0.148, h + 0.204)
        for v in (t - 0.071, t + h + 0.067):
            a = left + (cx - left) * (v - e) / (z - e)
            b = right + (cx - right) * (v - e) / (z - e)
            s.box("Ebony", (a + b) * 0.5, -0.076, v, b - a, 0.158, 0.106)
    else:
        s.box("Ebony", cx, -0.087, (z + e) / 2, 0.186, 0.173, z - e)
        for q in (-1, 1):
            for frac in (0.26, 0.58):
                a = cx - left if q < 0 else right - cx
                s.bar(
                    "Ebony",
                    (cx, e + (1 - frac) * (z - e) * 0.43),
                    (cx + q * a * frac, profile(s.plan, cx + q * a * frac) - 0.078),
                    -0.087,
                    0.15,
                    0.149,
                )


def tower(s, x, w, e):
    s.select("Turret")
    t = e + 1.91
    d = w * 0.512
    yc = 0.942
    a = x - w * 0.5
    b = x + w * 0.5
    s.block("Ebony", a, b, -0.261, 2.185, e - 0.24, t)
    for k in (-1, 1):
        for off in (0.08, 0.193):
            s.box(
                "Ebony", x + k * (w * 0.5 - off), -0.183, e - 0.32, 0.097, 0.284, 1.774
            )
    for low, high in ((e - 0.063, e + 0.043), (t - 0.24, t - 0.169)):
        s.block("Brass", a - 0.041, b + 0.041, -0.304, -0.252, low, high)
    for h, delta in (
        (e - 0.964, 0.077),
        (e - 0.218, 0.109),
        (t - 0.094, 0.161),
        (t + 0.041, 0.245),
    ):
        s.box("Ebony", x, yc, h, w + 2 * delta, w + 0.222 + 2 * delta, 0.134)
    s.select("Roundel")
    # New geometric merchant's mark. The source's painted signs are not used.
    z = e + 0.859
    s.rod("Gold", (x, -0.285, z), (x, -0.391, z), 0.658, 8)
    s.rod("Navy", (x, -0.394, z), (x, -0.422, z), 0.58, 8)
    for k in range(8):
        theta = math.tau * k / 8
        s.bar(
            "Gold",
            (x + 0.123 * math.sin(theta), z + 0.123 * math.cos(theta)),
            (x + 0.41 * math.sin(theta), z + 0.41 * math.cos(theta)),
            -0.439,
            0.07,
            0.045,
        )
    s.rod("Gold", (x, -0.441, z), (x, -0.475, z), 0.176, 16)
    s.select("Spire")
    r = d + 0.327
    base = [
        (x + u * r, yc + v * r, t + 0.066)
        for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    peak = (x, yc, t + 0.911)
    s.mesh(
        "TileRoof",
        [*base, peak],
        [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (3, 2, 1, 0)],
    )
    for pt in base:
        s.rod("Ridge", pt, peak, 0.041, 8)
    s.turned(
        "Lead", x, yc, [(t + 0.845, 0.176), (t + 0.955, 0.109), (t + 1.415, 0.028)]
    )
    s.oval("Gold", x, yc, t + 1.424, 0.076, 0.076, 0.097)


def flue(s, x, y, t):
    s.select("Stacks")
    s.box("Brick", x, y, t - 0.67, 0.669, 1.057, 1.34)
    for z, b in ((t - 0.158, 0.105), (t - 0.018, 0.135)):
        s.box("BrownBrick", x, y, z, 0.77, 1.143, b)
    for k in (-1, 0, 1):
        u = y + k * 0.352
        h = t + 0.412 + 0.114 * (k == 0)
        s.rod("Russet", (x, u, t), (x, u, h), 0.116, 12)
        s.rod("Terracotta", (x, u, h - 0.06), (x, u, h), 0.143, 12)
        s.rod("Shadow", (x, u, h), (x, u, h + 0.008), 0.084, 12)


def roof(s):
    p = s.plan
    s.level = "Roof"
    w, d, z, g = p.w, p.depth, p.height, p.lot["gable"]
    s.select("Roof")
    if g:
        left = p.tower_width
        right = w - left
        center = g["center"]
        peak = g["apex"]
        s.prism("Infill", [(left, z), (right, z), (center, peak)], d - 0.224, d)
        for x in (left, right):
            s.bar(
                "TileRoof",
                (x, z + 0.115),
                (center, peak + 0.115),
                d / 2,
                0.171,
                d + 0.676,
            )
            s.box(
                "Ebony", min(w - 0.056, max(0.056, x)), d / 2, z - 0.048, 0.112, d, 0.31
            )
        s.rod(
            "Ridge",
            (center, -0.362, peak + 0.206),
            (center, d + 0.248, peak + 0.206),
            0.106,
        )
        if left:
            for x in (left * 0.5, w - left * 0.5):
                s.box("TileRoof", x, d * 0.55, z, left, d * 0.90, 0.108)
                tower(s, x, left - 0.023, z)
        if p.lot.get("stacks"):
            flue(s, w * 0.64, d * 0.726, peak + 0.16)
    else:
        peak = z + 1.796
        with s.along((w, 0), (w, d)):
            for y in (-0.193, d + 0.189):
                s.bar(
                    "TileRoof",
                    (y, z + 0.037),
                    (d * 0.50, peak),
                    w * 0.5,
                    0.135,
                    w - 0.004,
                )
            for x in (0.006, w - 0.21):
                s.prism("Brick", [(0, z), (d, z), (d / 2, peak)], x, x + 0.198)
        s.rod("Ridge", (0, d / 2, peak + 0.048), (w, d / 2, peak + 0.048), 0.103)
        s.box("Ebony", w / 2, -0.134, z - 0.046, w, 0.262, 0.202)
        if p.lot.get("stacks", True):
            flue(s, 0.48, d * 0.472, peak + 0.626)
        n = p.lot.get("dormers", 0)
        for k in range(n):
            x = w * (k + 0.5) / n
            b = min(1.784, w * 0.72 / n)
            s.select("Dormers")
            s.box("Lead", x, 2.65, z + 0.756, b + 0.167, 3.396, 1.044)
            s.box("TileRoof", x, 2.64, z + 1.34, b + 0.312, 3.722, 0.135)
            s.box("Shadow", x, 0.912, z + 0.902, b, 0.069, 0.685)
            for j in range(4):
                s.box("Ivory", x + (j / 3 - 0.5) * b, 0.85, z + 0.9, 0.046, 0.08, 0.712)
            for q in (-1, 1):
                s.box("Ivory", x, 0.85, z + 0.908 + q * 0.339, b + 0.06, 0.106, 0.066)
            s.panel("Glazing", x - b / 2, x + b / 2, 0.889, z + 0.61, z + 1.23)


def construct(s):
    MATERIALS.update(
        Ebony=("332626", 0.52, 0.04, "wood"),
        Infill=("fff5df", 0.84, 0, "stone"),
        TileRoof=("ed9a76", 0.79, 0, "slate"),
    )
    p = s.plan
    if p.tower_width:
        tavern(s)
    else:
        shop(s)
    s.level = "F0"
    s.select("Foundation")
    s.block("Mortar", 0, p.w, 0, p.depth, -0.24, 0.104)
    for x in (0.002, p.w - 0.219):
        s.block("Brick", x, x + 0.217, 0.263, p.depth - 0.22, 0, p.height)
    s.block("Brick", 0.003, p.w - 0.003, p.depth - 0.22, p.depth, 0, p.height)
    for x in (0.103, p.w - 0.103):
        s.select("Pipes")
        s.rod("Iron", (x, -0.208, 0.12), (x, -0.208, p.height + 0.016), 0.058, 10)
        for i in range(1, int(p.height), 2):
            s.rod("Iron", (x, -0.208, i), (x, -0.208, i + 0.119), 0.077, 10)
    timbers(s)
    roof(s)


def tavern(s):
    """Double lobby with oak leaves and leaded lights. Exterior shell only."""
    s.level = "F0"
    w, z, paint = s.plan.w, s.plan.levels[1], s.plan.lot["paint"]
    c = w * 0.5
    a, b = c - 1.11, c + 1.11
    t = z - 0.731
    s.select("TavernFace", 0.006)
    s.block("Ebony", 0, w, 0, 0.25, t, z)
    for u, v in [(0, a), (b, w)]:
        s.block("Brick", u, v, -0.033, 0.32, 0, 0.79)
        s.block("Mortar", u, v, -0.137, 0.32, 0.78, 0.872)
        s.block("Ebony", u, v, -0.061, 0.30, 0.872, 1.001)
        s.block("Ink", u, v, 1.318, 1.364, 0.841, t)
        s.block("Oak", u, v, 0.005, 1.36, 0.891, 0.956)
        s.block("Ebony", u, v, 0.03, 1.368, t - 0.089, t)
        s.panel("Glazing", u, v, 0.099, 0.96, t)
        span = v - u
        for frac in [0, 0.5, 1]:
            x = u + span * frac
            if frac in (0, 1):
                x += 0.153 if not frac else -0.153
            s.select("OakPiers", 0.008)
            s.box("Ebony", x, -0.008, t * 0.5, 0.252, 0.39, t)
            s.box(paint, x, -0.18, t * 0.5, 0.172, 0.095, t - 0.484)
            for h in (0.48, 1.12, t - 0.438, t - 0.162):
                s.box("Mahogany", x, -0.076, h, 0.326, 0.385, 0.14)
                s.box("Brass", x, -0.075, h + 0.075, 0.312, 0.401, 0.03)
        s.select("LeadedLights")
        for j in range(10):
            x = u + span * (j + 0.5) / 10
            wid = span / 10
            s.box("Ebony", x - wid / 2, 0.017, (t + 0.95) * 0.5, 0.052, 0.143, t - 0.95)
            for k in (0, 1):
                level = 2.375 + k * (t - 2.423) / 2
                top = level + (t - 2.423) / 2
                verts = [
                    (x, level),
                    (x + wid / 2, (level + top) / 2),
                    (x, top),
                    (x - wid / 2, (level + top) / 2),
                ]
                s.prism(["Ochre", "Red", "Forest"][(j + k) % 3], verts, 0.049, 0.078)
                for start, end in zip(verts, verts[1:] + verts[:1]):
                    s.bar("Brass", start, end, 0.027, 0.02, 0.025)
        for h in (1.014, 1.569, 2.38, t - 0.05):
            s.box("Ebony", (u + v) / 2, 0.01, h, span, 0.132, 0.065)
        s.select("WindowSeats", 0.005)
        s.box("Claret", (u + v) / 2, 0.877, 1.19, span - 0.34, 0.244, 0.48)
        for j in (-1, 1):
            x = (u + v) / 2 + j * span * 0.254
            s.rod("Brass", (x, 0.609, t), (x, 0.609, 2.264), 0.016)
            s.turned(
                "Light", x, 0.609, [(2.011, 0.252), (2.061, 0.268), (2.264, 0.083)]
            )
            s.turned("Brass", x, 0.609, [(2.261, 0.084), (2.339, 0.057)])
            s.light(x, 0.548, 1.912, 18, 0.19)
    s.select("Entry")
    s.block("Ink", a - 0.15, b + 0.15, 1.16, 1.34, 0, t)
    s.block("Limestone", a, b, -0.214, 1.184, 0, 0.126)
    for k in (-1, 1):
        x = c + k * 0.552
        s.block("Ebony", x - 0.544, x + 0.544, 0.078, 0.179, 0.133, 1.08)
        s.panel("Glazing", x - 0.512, x + 0.512, 0.158, 1.08, 2.561)
        s.box("Brass", x, 0.066, 0.274, 1.038, 0.041, 0.197)
        for j in (-1, 1):
            s.box(paint, x + j * 0.469, 0.11, 1.355, 0.145, 0.16, 2.44)
            s.box("Mahogany", x + j * 0.211, 0.045, 0.694, 0.385, 0.08, 0.521)
            s.box("Ebony", x + j * 0.211, -0.003, 0.694, 0.313, 0.026, 0.441)
        for j in (-1, 0, 1):
            s.box("Oak", x + j * 0.252, 0.086, 1.759, 0.036, 0.059, 1.387)
        for h in (1.062, 1.685, 2.211, 2.50):
            s.box(paint, x, 0.073, h, 1.029, 0.11, 0.087)
        u = c + k * 0.105
        s.rod("Gold", (u, -0.082, 0.948), (u, -0.082, 1.357), 0.027)
        for h in (0.948, 1.357):
            s.rod("Brass", (u, -0.09, h), (u, 0.048, h), 0.022)
    s.select("Lintel", 0.005)
    s.box(paint, c, 0.041, (t + 2.55) / 2, 2.291, 0.244, t - 2.55)
    s.sign("PUBLIC  HOUSE", c, -0.09, (t + 2.55) / 2, 1.802, 0.132)
    for v, h, depth, tone in [
        (z - 0.338, 0.741, 0.241, "Ebony"),
        (z - 0.356, 0.583, 0.275, paint),
        (z - 0.647, 0.096, 0.337, "Ebony"),
        (z - 0.006, 0.126, 0.354, "Ebony"),
        (z + 0.074, 0.087, 0.398, "Lead"),
    ]:
        s.box(tone, c, -depth / 2, v, w - 0.049, depth, h)
    for y in (z - 0.553, z - 0.121):
        s.box("Gold", c, -0.281, y, w - 0.523, 0.024, 0.016)
    s.sign(s.plan.lot["label"], c, -0.287, z - 0.344, w * 0.566, 0.259)
    for k, label in [(-1, "ALES"), (1, "WINES")]:
        s.sign(label, c + k * w * 0.374, -0.287, z - 0.344, w * 0.202, 0.151)
