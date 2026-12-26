"""Local changes to a partly denoised field. No input photo or post-decode edits."""


def region(g, parent, key, box, output, fade, *, source="early"):
    """Remap one masked region of the noisy sample and resume diffusion later."""
    from krea_fit import node

    w0, h0 = [g["latent"]["inputs"][k] for k in ("width", "height")]
    if not (0 < fade <= min(output[2:]) // 2):
        raise ValueError("Check feather size")
    for x, y, w, h in [box, output]:
        if (
            min(x, y) < 0
            or min(w, h) < 64
            or any(i % 8 for i in [x, y, w, h])
            or x + w > w0
            or y + h > h0
        ):
            raise ValueError("Check latent region")
    sx, sy, sw, sh = box
    x, y, w, h = output
    g[key + "x"] = node(
        "LatentCut", samples=[source, 0], dim="x", index=sx // 8, amount=sw // 8
    )
    g[key + "src"] = node(
        "LatentCut", samples=[key + "x", 0], dim="y", index=sy // 8, amount=sh // 8
    )
    g[key + "dst"] = node(
        "LatentUpscale",
        samples=[key + "src", 0],
        width=w,
        height=h,
        upscale_method="bicubic",
        crop="disabled",
    )
    g[key + "mask"] = node("SolidMask", value=1.0, width=w, height=h)
    g[key + "edge"] = node(
        "FeatherMask",
        mask=[key + "mask", 0],
        left=fade,
        right=fade,
        top=fade,
        bottom=fade,
    )
    g[key] = node(
        "LatentCompositeMasked",
        destination=[parent, 0],
        source=[key + "dst", 0],
        mask=[key + "edge", 0],
        x=x,
        y=y,
        resize_source=False,
    )
    return key


def split(g, end):
    from krea_fit import node

    if end not in (1, 2, 3, 4, 5, 6):
        raise ValueError("Check interval")
    s = g.pop("sampler")["inputs"].copy()
    s.pop("denoise")
    s["noise_seed"] = s.pop("seed")
    g["early"] = node(
        "KSamplerAdvanced",
        **s,
        add_noise="enable",
        start_at_step=0,
        end_at_step=end,
        return_with_leftover_noise="enable",
    )
    s["latent_image"] = ["early", 0]
    g["sampler"] = node(
        "KSamplerAdvanced",
        **s,
        add_noise="disable",
        start_at_step=end,
        end_at_step=s["steps"],
        return_with_leftover_noise="disable",
    )
    return g


def four_shape(base, fuller):
    """Test the same mass distribution across four different projections in W1."""
    if "guide" in base or base["latent"]["inputs"] != dict(
        width=1792, height=1024, batch_size=1
    ):
        raise ValueError("Check four-view layout")
    g = split(base, 4)
    r = "early"
    # One region for each projected hip span. Preserve the ankles and floor.
    for k, (left, right) in enumerate(((40, 24), (56, 16), (40, 24), (32, 32))):
        x = k * 448
        if not fuller:
            left -= 16
            right -= 8
        r = region(
            g,
            r,
            "hips" if not k else f"seat{k}",
            (x + 56, 392, 336, 352),
            (x + 56 - left, 392, 336 + left + right, 352),
            72,
        )
    for k in (0, 1):
        x = k * 448
        extra = (56 if fuller else 40) + 8 * k
        r = region(
            g,
            r,
            f"chest{k}",
            (x + 144, 216, 224, 152),
            (x + 144, 216, 224 + extra, 168),
            48,
        )
    g["sampler"]["inputs"]["latent_image"] = [r, 0]
    return g


def relaxed_shape(base, fuller):
    """Keep the text-only N1/N2 face and stance while testing fuller proportions."""
    if "guide" in base or base["latent"]["inputs"]["width"] != 832:
        raise ValueError("Check text-only standing trial")
    g = split(base, 4)
    sx, hx = (80, 72) if fuller else (56, 48)
    r = region(g, "early", "stride", (232, 528, 400, 592), (232, 496, 400, 624), 80)
    r = region(
        g,
        r,
        "hips",
        (240, 512, 368, 400),
        (240 - hx, 512, 368 + hx + 24, 400),
        96,
        source=r,
    )
    r = region(g, r, "chest", (352, 264, 232, 200), (352, 264, 232 + sx, 224), 64)
    r = region(g, r, "waist", (272, 408, 304, 168), (288, 408, 272, 168), 56)
    r = region(
        g, r, "abdomen", (400, 472, 192, 216), (400, 472, 208, 216), 56, source=r
    )
    g["sampler"]["inputs"]["latent_image"] = [r, 0]
    return g


def contour(base, end, amount, long=False):
    """Test the relative widths only on the straight, clothed, front proposal."""
    if (
        amount not in (1, 2)
        or base["latent"]["inputs"]["width"] != 832
        or "front" not in base["guide"]["inputs"]["image"]
    ):
        raise ValueError("Check front")
    g = split(base, end)
    r = "early"
    # The legs are lengthened at the top. Leave the feet and fingertips alone.
    if long:
        r = region(g, r, "stride", (168, 488, 512, 624), (168, 456, 512, 656), 80)
    r = region(
        g,
        r,
        "hips",
        (232, 464, 384, 352),
        (224, 464 - 8 * long, 400, 352 + 8 * long),
        80,
        source=r,
    )
    r = region(
        g,
        r,
        "chest",
        (264, 248, 320, 192),
        (264 - 16 * amount, 248, 320 + 32 * amount, 192),
        64,
    )
    r = region(
        g,
        r,
        "waist",
        (224, 360, 400, 192),
        (224 + 24 * amount, 360 - 8 * long, 400 - 48 * amount, 192),
        72,
    )
    g["sampler"]["inputs"]["latent_image"] = [r, 0]
    return g


def natural_shape(base, chest, seat, waist, fall, belly, end):
    """Give the lower chest room and soften the contour below the waist."""
    if (
        base["guide"]["inputs"]["image"] != "studyfitopenreachcloserightquarter832.png"
        or fall not in (0, 8, 16)
        or belly not in (0, 8, 16, 24, 32)
        or not chest
        or not seat
        or not waist
    ):
        raise ValueError("Check diagonal fit")
    g = angled_shape(base, chest, seat, waist, 24, end)
    g["chest"]["inputs"]["y"] += fall
    r = "waist"
    if belly:
        r = region(
            g,
            r,
            "abdomen",
            (336, 456, 224, 208),
            (336, 456, 224 + belly, 208),
            56,
            source=r,
        )
    g["sampler"]["inputs"]["latent_image"] = [r, 0]
    return g


def angled_shape(base, chest, seat, waist=8, lift=24, end=4):
    """Direct a right-facing 45-degree design in one partly denoised field."""
    if base["guide"]["inputs"]["image"] not in (
        "studyfitopencloserightquarter832.png",
        "studyfitopenreachcloserightquarter832.png",
    ):
        raise ValueError("Check Q2 diagonal")
    if (
        chest not in (0, 32, 48, 64, 80)
        or seat not in (0, 24, 40, 56)
        or waist not in (0, 8, 16, 24)
        or lift not in (0, 24, 40)
    ):
        raise ValueError("Check offsets")
    g = split(base, end)
    r = "early"
    if lift:
        r = region(
            g, r, "stride", (200, 504, 384, 600), (200, 504 - lift, 384, 600 + lift), 72
        )
    if seat:
        r = region(
            g,
            r,
            "hips",
            (208, 496, 352, 320),
            (208 - seat, 496, 352 + seat + 8, 320),
            80,
            source=r,
        )
    if chest:
        r = region(
            g, r, "chest", (288, 264, 288, 184), (288, 264, 288 + chest, 192), 64
        )
    if waist:
        r = region(
            g,
            r,
            "waist",
            (248, 376, 304, 168),
            (248 + waist, 376, 304 - 2 * waist, 168),
            64,
        )
    g["sampler"]["inputs"]["latent_image"] = [r, 0]
    return g
