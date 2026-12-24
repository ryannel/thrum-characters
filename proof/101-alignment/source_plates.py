"""Private boards. Coordinates stay in the same registered photograph."""

from PIL import Image, ImageDraw, ImageOps
import cv2
import numpy as np
from plates import label, MINT, INK, AMBER, BG, MUTED, font
from cache100 import proof
from inspection.crown_address import name


def capture(path, rec):
    a = rec["rest_to_action"]
    b = rec["front_to_action"]
    im = Image.new("RGB", (1110, 574), BG)
    pen = ImageDraw.Draw(im)
    for i, (key, title, test) in enumerate(
        (
            (a["fixed"], "Requested camera at rest", a),
            (a["live"], "Returned smile", None),
            (b["fixed"], "Original front smile", b),
        )
    ):
        x = 10 + 366 * i
        label(pen, (x, 9), title, 21, INK, True)
        im.paste(ImageOps.contain(proof(key).convert("RGB"), (358, 454)), (x, 51))
        if test is None:
            label(pen, (x, 519), "Excluded before fitting", 18, AMBER, True)
        else:
            label(
                pen,
                (x, 519),
                f'{test["distinct"]} distinct matches to return',
                18,
                MINT,
            )
    im.save(path, quality=95, subsampling=0)


def registration(path, view, action, field, tests, frames):
    from fixed_skull import band_entry

    im = Image.new("RGB", (1090, 375), BG)
    pen = ImageDraw.Draw(im)
    entry = field[action].get("test", {})
    val = entry.get("delta_px")
    caption = (
        f"{val:+.1f} px on average"
        if entry.get("status") in ("within", "drift")
        else "No reliable pair"
    )
    for i, k in enumerate(("smile", action)):
        obs, tile = band_entry(view, k, tests, frames)
        x = 10 + 540 * i
        label(pen, (x, 10), k.capitalize() + "    /    " + view, 22, INK, True)
        if tile is None:
            label(pen, (x, 78), "Registration unsupported", 18, AMBER)
            continue
        if obs["sha"] != field[k]["sha"] or obs["origin"] != field[k]["origin"]:
            raise ValueError("Changed source or crop")
        im.paste(tile.resize((530, 260), Image.Resampling.LANCZOS), (x, 53))

        def y(h):
            return 53 + (h + 0.5) * 260 / tile.height - 0.5

        for anchor, hit in zip(field["smile"]["hits"], field[k]["hits"]):
            if anchor["edge"] is None:
                continue
            u = x + (anchor["x"] + 0.5) * 530 / tile.width - 0.5
            v = y(anchor["edge"])
            pen.line((u - 34, v, u + 34, v), fill=BG, width=5)
            pen.line((u - 33, v, u + 33, v), fill=MINT, width=3)
            if i and hit["edge"] is not None and hit["reliable"]:
                w = y(hit["edge"])
                pen.line((u - 22, w, u + 22, w), fill=BG, width=5)
                pen.line((u - 21, w, u + 21, w), fill=AMBER, width=3)
    label(pen, (10, 329), "Green marks the original edge in the smile", 18, MINT)
    label(pen, (550, 329), caption, 18, AMBER, True)
    im.save(path, quality=96, subsampling=0)


def mouth(path, scene, entries, cam, photo, audit):
    s, g, patches = scene
    peak = np.where(g["opening"].likely)
    if not len(peak[0]):
        raise ValueError("Missing opening")
    u, v = (
        np.rint(
            np.clip([np.median(peak[1]), np.median(peak[0])], [200, 100], [400, 300])
        ).astype(int)
        * 2
    )
    raw = Image.fromarray(s.rgb).resize((1200, 800), Image.Resampling.LANCZOS)
    # Both halves share the crop even when the candidate loses teeth.
    tiled = [raw.copy() for _ in range(4)]
    pens = [ImageDraw.Draw(x) for x in tiled]
    rows = [r for r in entries if not r["models"]["recorded"]["disputed"]]
    used = sum(r["used"] for r in rows)
    uncertain = 0
    for row in rows:
        mask = patches[row["index"]].likely
        ids = row["models"]
        sel = ids[cam]
        old = ids["recorded"]
        changed = row["used"] and (old["number"] != sel["number"] or not sel["used"])
        uncertain += int(changed)
        col = MUTED if not row["used"] else AMBER if changed else MINT
        pen = pens[2]
        for c in cv2.findContours(
            mask.astype("B"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )[0]:
            coords = (c.reshape(-1, 2) * 2 + 0.5).ravel().tolist()
            if len(coords) > 2:
                pen.line(coords, fill=col, width=3)
        ys, xs = np.where(mask)
        cx, cy = int(np.median(xs) * 2), int(np.median(ys) * 2)
        text = name(sel["number"]) if sel["number"] is not None else "?"
        if not row["used"]:
            text = name(old["number"]) + "×"
        elif not sel["used"] and text != "?":
            text += "?"
        pen.rounded_rectangle((cx - 28, cy - 15, cx + 28, cy + 15), radius=6, fill=BG)
        pen.text((cx, cy), text, fill=col, font=font(19, True), anchor="mm")
    if photo is None:
        im = Image.new("RGB", (1308, 420), BG)
        d = ImageDraw.Draw(im)
        for i, j in enumerate((0, 2)):
            x = 12 + 648 * i
            title = (
                s.action.capitalize() + "    /    " + s.bearing
                if not i
                else cam + "    /    " + str(used) + " fitted labels"
            )
            label(d, (x, 12), title, 22, INK, True)
            im.paste(
                tiled[j]
                .crop((u - 400, v - 200, u + 400, v + 200))
                .resize((636, 318), Image.Resampling.LANCZOS),
                (x, 53),
            )
        label(
            d,
            (12, 380),
            "× marks a scored label excluded from the fit. No seam test for this action.",
            18,
            MUTED,
        )
        im.save(path, quality=96, subsampling=0)
        return
    count = 0
    for key, contact in photo["contacts"].items():
        status = audit["points"].get(key, {}).get("views", {}).get(s.bearing, {})
        if "fixed" not in status:
            continue
        count += 1
        a = np.array(contact["xy"]) * 2 + 0.5
        b = a + np.array(status["fixed"]) * 2 * s.plane.pitch / s.plane.step
        x, y = a
        for mode, pt, col in [(1, a, MINT), (3, b, AMBER)]:
            p = pens[mode]
            if mode == 1:
                p.line((x, y, x, y + 24), fill=MINT, width=3)
                p.rounded_rectangle((x - 17, y + 23, x + 17, y + 49), radius=4, fill=BG)
                p.text((x, y + 36), key, font=font(17, True), fill=MINT, anchor="mm")
            else:
                for w, c in [(8, BG), (4, AMBER)]:
                    p.line((*a, *b), fill=c, width=w)
                p.ellipse((x - 6, y - 6, x + 6, y + 6), fill=MINT, outline=BG, width=2)
            X, Y = pt
            p.ellipse((X - 6, Y - 6, X + 6, Y + 6), fill=col, outline=BG, width=2)
    im = Image.new("RGB", (1308, 753), BG)
    d = ImageDraw.Draw(im)
    label(d, (12, 10), s.action.capitalize() + "    /    " + s.bearing, 23, INK, True)
    label(
        d,
        (660, 10),
        ("Recorded" if cam == "recorded" else "Trial")
        + "    /    "
        + str(count)
        + " visible junctions",
        22,
        INK,
        True,
    )
    titles = [
        "Original photograph",
        "Green marks the measured gaps",
        "? rejected in trial    /    × never fitted",
        "Orange marks projections of shared 3D points",
    ]
    for i, tile in enumerate(tiled):
        x, y = 12 + (i % 2) * 648, 51 + (i // 2) * 330
        label(d, (x, y), titles[i], 19, INK, True)
        im.paste(
            tile.crop((u - 400, v - 180, u + 400, v + 180)).resize(
                (636, 286), Image.Resampling.LANCZOS
            ),
            (x, y + 31),
        )
    count_text = f"{used} fitted labels    /    {uncertain} changed or lost support"
    label(d, (12, 713), count_text, 18, AMBER if uncertain else MUTED)
    label(
        d,
        (660, 713),
        "Free 3D points use the gaps visible in the photographs.",
        17,
        MUTED,
    )
    im.save(path, quality=96, subsampling=0)
