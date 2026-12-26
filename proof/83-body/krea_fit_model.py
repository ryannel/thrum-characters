"""A flat, clothed synthetic model on the same rays as Krea's depth control.

The only design-specific numbers are dimensionless face proportions. There
are no photograph inputs. The analytic colour is an input for experiments
only, never measured skin, nor a reference for detail or for material baking.
"""

from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from h3_pose_study import source, scene, body, raster, interp
from krea_fit_depth import projection, build_form, VIEWS, RING
from krea_fit import node

SKIN = np.float32([220, 181, 161])
FABRIC = np.float32([61, 110, 108])


@lru_cache(maxsize=1)
def model():
    from krea_project import filled

    bare, _ = body("relaxed", -18, -40, 10, 2)
    full, tri, _ = filled()
    if not np.array_equal(source()[1], tri[: len(source()[1])]):
        raise ValueError("Check rig topology")
    xyz = np.vstack((build_form(bare), full[len(bare) :]))
    # Approximate the chosen face using normalised front proportions.
    # This shift moves the lower lip and chin up relative to the eyes.
    x, y, z = xyz.T
    fall = np.clip((z - 0.60) / 0.67, 0, 1) * np.clip((0.82 - np.abs(x)) / 0.25, 0, 1)
    xyz[:, 1] += fall * np.interp(
        y, [6.0, 6.19, 6.6, 6.88, 7.284, 7.6], [0, 0.05, 0.056, 0.014, 0, 0]
    )
    xyz[:, 0] *= 1 + fall * np.interp(y, [6.1, 6.65, 7.2, 7.4], [0, 0.02, 0, 0])
    mesh = trimesh.Trimesh(xyz, tri, process=False)
    return xyz, tri, np.asarray(mesh.vertex_normals), bare


def camera(view, head):
    xyz, tri, normals, bare = model()
    if view not in RING:
        raise ValueError("Check range view")
    key = ("gentle" if view.startswith("low") else "") + "freeform" + view
    pose = VIEWS[view]
    if view.startswith("low"):
        pose = pose[0], -45
    cam, _, w, h = scene(bare, pose, 768)
    if head:
        # The close camera is aimed at the head at eye height. The torso is
        # outside this field of view, including on the low diagonals.
        local = (xyz - np.array([0.0, 7.24, 0.57])) @ cam.R.T
        q = local.copy()
        q[:, :2] *= np.array([300.0, -300.0]) / (1.0 - local[:, 2:3] / 22.0)
        q[:, :2] += [w / 2, h * 0.425]
    else:
        q = projection(key)[0]
        # Include the two eyeball helpers and use exactly the same projection
        # as the body camera for the slightly adjusted head and eyes.
        original = cam.project(bare)
        z = original[:, 2]
        pivot = (z.max() + z.min()) / 2
        center = np.array([w / 2, h / 2])
        uv = (original[:, :2] - center) / (1.0 - (original[:, 2:3] - pivot) / 48.0)
        stretch = np.min((center * 1.77) / np.ptp(uv, axis=0))
        mid = (uv.min(0) + uv.max(0)) / 2
        new = cam.project(xyz)
        new[:, :2] = center + stretch * (
            (new[:, :2] - center) / (1.0 - (new[:, 2:3] - pivot) / 48.0) - mid
        )
        scope = bare[:, 1] < 5.9
        if not np.allclose(new[: len(bare)][scope], q[scope], atol=0.01):
            raise ValueError("Camera drift")
        q = new
    return q, tri, cam.R, normals, w, h


@lru_cache(maxsize=1)
def dots():
    # A fixed random field in object space. Its expected density is the same
    # at a given surface point whether a front, profile or rear camera sees it.
    rng = np.random.default_rng(707)
    p = rng.uniform([-1.0, 5.6, -0.6], [1.0, 8.65, 1.9], size=(53000, 3))
    return cKDTree(p), rng.uniform(0.0045, 0.012, len(p)), rng.uniform(0.5, 1.0, len(p))


def colour(points, eye, arm, facing, *, grain=False):
    x, y, z = points.T
    ax = np.abs(x)
    cloth = (~arm) & (y > -1.9) & (y < 5.53 + np.minimum(ax, 1.2) ** 2 * 0.67)
    cloth &= ~((y > 1.92) & (y < 2.22))
    cloth &= (y <= 4.2) | (ax < 1.53)
    # Opaque, continuous shorts and a fitted teal top.
    rgb = np.tile(SKIN, (len(y), 1))
    rgb[cloth] = FABRIC
    inside = (y > 5.66) & (~eye) & (~cloth)
    if inside.any():
        tree, radius, contrast = dots()
        dist, k = tree.query(points[inside])
        blend = np.exp(-0.75 * (dist / radius[k]) ** 2) * contrast[k]
        blend *= np.clip((y[inside] - 5.66) / 0.43, 0, 1)
        if grain:
            # 3D pigment before rasterisation. No camera-specific seam.
            spot = np.exp(-0.49 * (dist / radius[k]) ** 2) * contrast[k]
            weight = np.clip((y[inside] - 5.66) / 0.43, 0, 1)
            rgb[inside] -= (spot * weight)[:, None] * [91, 119, 107]
            if grain != "soft":
                rgb[inside] += texture(points[inside])[:, None] * [8, 10, 9]
            # Soft white bounce beneath the jaw on the physical guide.
            neck = np.exp(-(((y[inside] - 6.015) / 0.34) ** 2))
            rgb[inside] += neck[:, None] * [18, 17, 15]
        else:
            rgb[inside] -= blend[:, None] * [47, 60, 55]
    # Guide values only. Keep the brow and lash margins entirely bare.
    sclera = eye & (z > 1.15)
    rgb[sclera] = [214, 205, 193]
    r = np.hypot(ax - 0.3075, y - 7.284)
    rgb[sclera & (r < 0.057)] = [74, 105, 73]
    rgb[sclera & (r < 0.025)] = [32, 32, 24]
    front = (z > 1.30) & (ax < 0.68) & (~eye)
    blush = np.exp(-(((ax - 0.41) / 0.185) ** 2) - ((y - 7.01) / 0.13) ** 2)
    rgb[front] += blush[front, None] * [2, -13, -10]
    # Lip width is approximately 0.83 times the pupil spacing of A1.
    half_width = 0.298 if grain else 0.26
    dist = y - (6.655 + 0.033 * (ax / half_width) ** 2)
    edge = np.clip(1.0 - (ax / half_width) ** 2, 0, 1) ** 0.70
    if grain and grain != "soft":
        edge *= 1.22
    lip = (
        front
        & (dist < edge * (0.063 + 0.022 * np.exp(-(((ax - 0.089) / 0.05) ** 2))))
        & (dist > -edge * 0.091)
    )
    rgb[lip] = [192, 121, 114]
    rgb[lip & (abs(dist) < 0.011)] = [112, 70, 65]
    nostril = front & (((ax - 0.11) / 0.04) ** 2 + ((y - 6.896) / 0.021) ** 2 < 1.0)
    rgb[nostril] = [127, 86, 74]
    # Small broad variation to make the surface readable. No cast shadows.
    return rgb * (0.936 + 0.064 * np.clip(facing, 0, 1))[:, None]


@lru_cache(maxsize=1)
def spectrum():
    return np.random.default_rng(353).standard_normal((96, 96, 96)).astype("f")


def texture(points):
    from scipy.ndimage import map_coordinates

    value = np.zeros(len(points), dtype="f")
    for scale, weight in ((17, 0.32), (79, 0.71), (214, 1.05)):
        value += weight * map_coordinates(
            spectrum(), points.T * scale, order=1, mode="grid-wrap"
        )
    return value


@lru_cache(maxsize=48)
def maps(view, head, grain=False):
    xyz, tri, _, _ = model()
    q, tri, rotation, normals, w, h = camera(view, head)
    hit, bary, z = raster(q, tri, w, h)
    region = hit >= 0
    idx = hit[region]
    points = interp(xyz, tri, idx, bary[region])
    direction = interp(normals, tri, idx, bary[region]) @ rotation[2]
    arms = source()[4]["arm"]
    eye = idx >= len(arms)
    arm = np.r_[arms, np.zeros(len(tri) - len(arms), bool)][idx]
    values = colour(points, eye, arm, direction, grain=grain)
    # The shader never samples camera-space photographs.
    rgb = np.full((h, w, 3), 193, np.uint8)
    rgb[region] = np.uint8(np.clip(values + 0.5, 0, 255))
    raw = z[region]
    depth = np.zeros((h, w), np.uint8)
    depth[region] = np.rint(105 + 150 * (raw - raw.min()) / np.ptp(raw))
    out = []
    for data in (depth, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        ok, blob = cv2.imencode(".png", data)
        if not ok:
            raise ValueError("Check model map")
        out.append(blob.tobytes())
    if grain:
        for firm in (False, True):
            weight = boundary(points, head, firm)
            if grain == "soft":
                weight = 0.45 + 0.56 * weight if head else 0.16 + 0.94 * weight
                weight = np.clip(weight, 0.0, 1.0)
            mask = np.full((h, w), 0.17, dtype="f")
            if grain == "soft":
                mask.fill(0.74 if head else 0.58)
            mask[region] = weight
            # Keep the transition in the guide, not on the final image.
            mask = cv2.GaussianBlur(mask, (0, 0), 4.0 if head else 1.65)
            ok, blob = cv2.imencode(".png", np.uint8(mask * 255 + 0.5))
            if not ok:
                raise ValueError("Check synthetic denoise mask")
            out.append(blob.tobytes())
    if grain == "soft" and not head:
        # A constant sampling schedule inside the head avoids a visible border
        # cutting across the eyes or temples. Carry it just past the silhouette.
        skull = np.zeros_like(depth)
        skull[region] = np.uint8(points[:, 1] > 5.85)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        feather = cv2.GaussianBlur(cv2.dilate(skull, kernel).astype("f"), (0, 0), 6)
        for weight in (0.54, 0.75):
            mask = 0.96 - (0.96 - weight) * feather
            ok, blob = cv2.imencode(".png", np.uint8(mask * 255 + 0.5))
            if not ok:
                raise ValueError("Check head schedule")
            out.append(blob.tobytes())
    return tuple(out)


def boundary(points, head, firm):
    x, y, z = points.T
    front = np.clip((z - 0.83) / 0.39, 0, 1)
    brow = (
        np.exp(-(((y - 7.458) / 0.106) ** 2) - ((abs(x) - 0.322) / 0.266) ** 4) * front
    )
    eye = (
        np.exp(-(((y - 7.282) / 0.101) ** 2) - ((abs(x) - 0.315) / 0.233) ** 4) * front
    )
    nape = np.clip((y - 5.73) / 0.59, 0, 1) * (1 - front)
    scalp = np.maximum(nape, np.clip((y - 7.33) / 0.31, 0, 1))
    if head:
        relief = 0.84 - 0.14 * firm
        top = 0.62 - 0.21 * firm
        lids = 0.21 + 0.10 * firm
    else:
        relief = 0.9 - 0.11 * firm
        top = 0.31 - 0.14 * firm
        lids = 0.13
    weight = relief + (top - relief) * scalp
    weight -= brow * 0.48 + eye * lids
    return np.clip(weight, 0.08, 1.0)


def guide(key, width):
    if width == 768 and key[:5] in ("level", "wider") and key[5:] in RING:
        return maps(key[5:], False, "soft")[4 if key[:5] == "level" else 5]
    if width == 768 and key[:5] in ("pearl", "loose", "tight"):
        head = key[5:].startswith("head")
        return maps(key[5:].removeprefix("head"), head, "soft")[
            {"pearl": 1, "loose": 2, "tight": 3}[key[:5]]
        ]
    if width != 768 or key[:5] not in ("range", "paint", "grain", "guard", "firms"):
        raise ValueError("Check map type")
    head = key[5:].startswith("head")
    view = key[5:].removeprefix("head")
    return maps(view, head, key[:5] not in ("paint", "range"))[
        {"range": 0, "paint": 1, "grain": 1, "guard": 2, "firms": 3}[key[:5]]
    ]


def study(view, head, amount, *, strength=0.9, seed=707):
    from krea_fit_depth import fixed
    from krea_fit_bare import CAMERA

    g = fixed(view, bare=True)
    suffix = ("head" if head else "") + view + "768.png"
    g["guide"]["inputs"]["image"] = "studyfitdepthrange" + suffix
    g["paint"] = node("LoadImage", image="studyfitdepthpaint" + suffix)
    g["ground"] = node("VAEEncode", pixels=["paint", 0], vae=["vae", 0])
    sample = g["sampler"]["inputs"]
    sample.update(latent_image=["ground", 0], denoise=amount, seed=seed)
    g["depth"]["inputs"]["strength"] = strength
    framing = (
        "A close studio photograph of her entire head and neck. A matte muted teal crew neck T-shirt. "
        if head
        else "Full length. Fitted matte opaque teal tank top and matching mid-thigh cycling shorts. Both feet in frame. "
    )
    angle = CAMERA.get(
        view, CAMERA["topright"] if view.startswith("top") else CAMERA["lowright"]
    )
    if view in ("quarter", "lowleft", "profile", "topleft"):
        angle = CAMERA[
            {
                "quarter": "rightquarter",
                "lowleft": "lowright",
                "profile": "right",
                "topleft": "topright",
            }[view]
        ].replace("right", "left")
    traits = (
        "Soft round face with full rosy cheeks, a soft chin, straight nose, large light green eyes and very full soft pink lips, a thick upper lip with a defined Cupid's bow and a rounded lower lip. Her lips meet gently with a hint of a smile. "
        if view not in ("rear", "topleft", "topright")
        else "Back of her round bald head and neck. "
    )
    g["positive"]["inputs"]["text"] = (
        "Photograph of a completely bald 22-year-old freckled Northern Irish woman with a fit curvy build. "
        + framing
        + angle
        + " Entirely smooth bare scalp, smooth skin across both brow ridges, bare pink eyelid edges and ears exposed. "
        + traits
        + "Fine scattered cinnamon freckles across the whole pale scalp, face, neck and shoulders. Flat frontal flash and strong white fill from all sides including beneath her chin. Uniform light grey. Unretouched photograph of natural skin, visible pores."
    )
    return g


def pilot():
    return {
        "dtp1": study("front", True, 0.40),
        "dtp2": study("front", True, 0.52),
        "dtp3": study("front", True, 0.62),
        "dtp4": study("rightquarter", True, 0.52),
        "dtp5": study("rightquarter", False, 0.46),
        "dtp6": study("rightquarter", False, 0.59),
        "dtp7": study("lowright", False, 0.46),
        "dtp8": study("lowright", True, 0.52),
    }


def grain(view, amount, *, detail=True, head=True, strength=0.9):
    g = study(view, head, amount, strength=strength)
    ph = g["paint"]["inputs"]
    ph["image"] = ph["image"].replace("depthpaint", "depthgrain")
    if detail:
        ph = g["positive"]["inputs"]
        pre = "Tiny individually distinct cinnamon freckles scattered all over her fair scalp, crown, temples, cheeks and neck. Natural pale ivory skin with crisp fine pores. "
        ph["text"] = pre + ph["text"].replace(
            "Flat frontal flash and strong white fill from all sides including beneath her chin. Uniform light grey. Unretouched photograph of natural skin, visible pores.",
            "Neutral diffuse albedo, even frontal lighting with fill from all sides and beneath the chin. Light grey background. Unretouched natural colour photograph on grainy film.",
        ).replace(
            "large light green eyes",
            "large light green eyes with fine radial fibres, round dark pupils, bare eyelid margins",
        )
    return g


def variants():
    return {
        "dtk1": grain("front", 0.52, detail=False),
        "dtk2": grain("front", 0.62, detail=False),
        "dtk3": grain("front", 0.52),
        "dtk4": grain("front", 0.62),
        "dtk5": grain("front", 0.58, strength=0.55),
        "dtk6": grain("rightquarter", 0.56),
        "dtk7": grain("lowright", 0.56),
        "dtk8": grain("rightquarter", 0.34, head=False),
    }


def protected(view, head, *, amount=0.64, firm=False, detail=False):
    g = grain(view, amount, detail=detail, head=head)
    source = g["guide"]["inputs"]["image"]
    g["field"] = node(
        "LoadImage",
        image=source.replace("depthrange", "depthfirms" if firm else "depthguard"),
    )
    g["region"] = node("ImageToMask", image=["field", 0], channel="red")
    g["masked"] = node("SetLatentNoiseMask", samples=["ground", 0], mask=["region", 0])
    g["spatial"] = node("DifferentialDiffusion", model=["apply", 0], strength=1.0)
    g["sampler"]["inputs"].update(latent_image=["masked", 0], model=["spatial", 0])
    return g


def gated():
    return {
        "dtw1": protected("front", True),
        "dtw2": protected("front", True, firm=True),
        "dtw3": protected("front", True, detail=True),
        "dtw4": protected("rightquarter", True),
        "dtw5": protected("rightquarter", False),
        "dtw6": protected("rightquarter", False, firm=True),
        "dtw7": protected("lowright", True),
        "dtw8": protected("lowright", False, firm=True),
    }


def soft(view, head, *, amount=0.64, firm=False, detail=False, pigment=True):
    g = protected(view, head, amount=amount, firm=firm, detail=detail)
    source = g["guide"]["inputs"]["image"]
    g["field"]["inputs"]["image"] = source.replace(
        "depthrange", "depthtight" if firm else "depthloose"
    )
    g["paint"]["inputs"]["image"] = source.replace(
        "depthrange", "depthpearl" if pigment else "depthpaint"
    )
    return g


def soft_pilot():
    return {
        "dtsm1": soft("front", True),
        "dtsm2": soft("front", True, firm=True),
        "dtsm3": soft("front", True, firm=True, detail=True),
        "dtsm4": soft("rightquarter", True),
        "dtsm5": soft("rightquarter", False, pigment=False),
        "dtsm6": soft("rightquarter", False, firm=True, amount=0.51),
        "dtsm7": soft("lowright", True, firm=True),
        "dtsm8": soft("lowright", False, firm=True, amount=0.51),
    }


def selected_text(
    view, head, *, amount=0.62, firm=True, style="features", guidance=1.0
):
    """Use the selected A1 language, excluding the groom and the side light."""
    from krea_fit import a1

    original = a1()
    g = soft(view, head, amount=amount, firm=firm)
    ph = g["positive"]["inputs"]
    prefix, detail = ph["text"].split(" Entirely smooth bare scalp", 1)
    if view in ("rear", "topleft", "topright"):
        identity = "The round bald crown, back of the head and both ears. Fine freckles on the nape of her neck."
    elif style == "features":
        src = original["change"]["inputs"]["text"]
        features = (
            src.split("unretouched. ", 1)[1]
            .split(" Vivid copper-red", 1)[0]
            .replace(" with long lashes, dark brows with a strong arch", "")
        )
        mouth = src.split("strands. ", 1)[1].split(" She wears", 1)[0]
        identity = features + " " + mouth
    elif style == "detail":
        src = original["positive"]["inputs"]["text"]
        identity = (
            src.split(" Dark feathery", 1)[0]
            .replace("separate individual lashes, ", "")
            .replace("She looks into the camera with natural", "She has natural")
        )
    else:
        raise ValueError("Check A1 words")
    if any(w in identity for w in ("lashes", "brows", "copper", "earrings")):
        raise ValueError("Check grooming")
    ph["text"] = (
        prefix
        + " Entirely smooth bare scalp"
        + detail.split("ears exposed.", 1)[0]
        + "ears exposed. "
        + identity
        + " Fine freckles dispersed over her forehead, scalp and temples. "
        "Very even, diffuse studio illumination including the sides of the head and underside of the jaw. "
        "Smooth neutral grey wall. Shot on a Canon EOS R5 with an 85mm lens on Kodak Portra 400. "
        "Natural skin texture, visible pores, completely unretouched."
    )
    if guidance > 1.0:
        g["negative"] = node(
            "CLIPTextEncode",
            clip=["clip", 0],
            text="Dark hair, hairline, stubble, eyebrows, black eyelashes, mascara. Porcelain skin, plastic, CGI, dark shadows and shiny highlights.",
        )
        g["sampler"]["inputs"]["cfg"] = guidance
    return g


def a1_test():
    return {
        "dto1": selected_text("front", True),
        "dto2": selected_text("front", True, style="detail"),
        "dto3": selected_text("front", True, style="detail", guidance=1.3),
        "dto4": selected_text("front", True, style="features", guidance=1.3),
        "dto5": selected_text("rightquarter", True),
        "dto6": selected_text("rightquarter", True, style="detail"),
        "dto7": selected_text("rightquarter", False, amount=0.56),
        "dto8": selected_text("lowright", True, style="detail"),
    }


def even(view, head, *, amount=0.52, style="features", field="grain", guidance=1.38):
    """Keep A1's words and let all visible features receive the same number of steps."""
    g = grain(view, amount, head=head, detail=False)
    text = selected_text(view, head, style=style, guidance=guidance)
    for key in ("positive", "negative"):
        g[key] = text[key]
    g["sampler"]["inputs"]["cfg"] = guidance
    g["paint"]["inputs"]["image"] = g["guide"]["inputs"]["image"].replace(
        "depthrange", "depth" + field
    )
    return g


def even_test():
    return {
        "dteq1": even("front", True),
        "dteq2": even("front", True, style="detail", field="pearl"),
        "dteq3": even("rightquarter", True),
        "dteq4": even("lowright", True),
        "dteq5": even("rightquarter", False, amount=0.44, field="pearl"),
        "dteq6": even("rightquarter", False, amount=0.6, guidance=1.6),
        "dteq7": even("lowright", False, amount=0.44, field="pearl"),
        "dteq8": even("lowright", False, amount=0.6, guidance=1.6),
    }


def whole(view, *, loose=False):
    g = soft(view, False, amount=0.62, pigment=False)
    source = g["guide"]["inputs"]["image"]
    g["field"]["inputs"]["image"] = source.replace(
        "depthrange", "depthwider" if loose else "depthlevel"
    )
    return g


def uniform_test():
    return {
        "dthd1": whole("rightquarter"),
        "dthd2": whole("rightquarter", loose=True),
        "dthd3": whole("lowright"),
        "dthd4": whole("lowright", loose=True),
        "dthd5": grain("rightquarter", 0.52, detail=False),
        "dthd6": grain("lowright", 0.52, detail=False),
    }


HEAD_PILOTS = {"front": "dtk1", "rightquarter": "dthd5", "lowright": "dthd6"}
BODY_PILOTS = {"rightquarter": "dthd1", "lowright": "dthd3"}


def head_series():
    return {
        "dtfinalhead" + view: grain(view, 0.52, detail=False)
        for view in RING
        if view not in HEAD_PILOTS
    }


def body_series():
    return {
        "dtfinalbody" + view: whole(view) for view in RING if view not in BODY_PILOTS
    }


def diagnostic_names(head):
    reused = HEAD_PILOTS if head else BODY_PILOTS
    prefix = "dtfinalhead" if head else "dtfinalbody"
    return {v: reused.get(v, prefix + v) for v in RING}
