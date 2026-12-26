"""Clothed A1 trials on stock Turbo with optional joint or depth cues."""

from datetime import datetime
import os
import re
import sys
from krea_variation import ROOT as FACE, account as prior
from krea_tint import HERE, read, encode, digest, exact
from krea_tint_run import cost, execute, RATE, session, MAX
from krea_spend import BUDGET, DISK

ROOT = FACE.parent / "fitting"
PRIOR = "8a41cea720bc266507dc540c7a0060f6eeb366821c7787668fcbd24c7390a7f5"
GROUPS = (
    "fronts",
    "shape",
    "hourglass",
    "volume",
    "contour",
    "views",
    "stance",
    "proportions",
    "detail",
    "bodyrefs",
    "separates",
    "natural",
    "ease",
    "relaxedpose",
    "sheetshape",
    "ciarafit",
    "smallturn",
    "buildfirst",
    "balance",
    "transition",
    "rowtest",
    "parts",
    "featurefirst",
    "localtext",
    "featureonly",
    "plainturn",
    "taper",
    "isolate",
    "crosscheck",
    "separatewords",
    "return45",
    "splitcontrol",
    "tiltpilot",
    "tiltplain",
    "platform",
    "depthpilot",
    "formpilot",
    "clearpilot",
    "steeptrial",
    "studiotrial",
    "gentletrial",
    "tencheck",
    "barelight",
    "seatonly",
    "smooth",
    "seedprobe",
    "paintcheck",
    "paintpilot",
    "grainpilot",
    "localnoise",
    "softnoise",
    "a1bare",
    "evenlight",
    "torsoonly",
    "wholehead",
    "headseries",
    "fixedwords",
    "bodyseries",
)
LIMIT = 384
WINDOWS = (MAX, 60, 90, 120, 150)
RESERVE = 0.30
POSE = "krea2_turbo_openpose_controlnet.safetensors"
OUTFITS = {
    "crop": "She wears two plain muted teal separates. A fitted, opaque sleeveless cropped dance top, with a round neckline and wide straps, ending at the bottom of her ribs. Bare midriff with navel visible. Fitted matching opaque bike shorts with a very soft, flat, low-rise edge sitting at her hip bones, legs to mid-thigh. Lightweight matte cotton jersey tailored to skim her contours. Soft edges lie flat against the skin.",
    "soft": "Her plain muted teal sleeveless short unitard is cut from lightweight opaque matte cotton jersey. A round neckline, wide straps and short fitted legs, ending halfway down her thighs. Tailored for a full bust, with enough ease for a few fine folds under the arms, at the waist and where the legs join the hips. It follows the contours without pulling in at the waist or digging into her legs.",
    "one": "She wears a plain muted teal short unitard, a single piece of soft matte opaque cotton jersey from shoulders to mid-thigh. Wide tank straps, a modest round neckline, fitted short legs and a continuous unbroken waist. The fabric follows her shape lightly, with tiny natural ripples at the joints. Flat, soft leg hems.",
    "two": "She wears a plain muted teal fitted cotton jersey tank with wide straps and a modest round neckline. Its hem ends just above soft matching mid-rise jersey shorts fitted to mid-thigh. Flat, narrow, gentle waistband. Opaque matte cotton that follows her shape lightly with tiny natural ripples.",
    "tee": "She wears a fitted muted teal cotton crew neck T-shirt ending at the waist, short sleeves, and soft slate blue mid-rise jersey shorts fitted to mid-thigh. Opaque matte knit, smooth narrow hems. The fabric drapes lightly over the body.",
}
SHAPE = {
    "ample": "She has a strong, full hourglass build. Her very large, full bust rests naturally on a narrow ribcage. A very small waist, a gently rounded lower abdomen. Generous hips appreciably broader than her shoulders. A large, round, full bottom. Strong, long legs with thick thighs and calves.",
    "figure": "She has a voluptuous, full-figured hourglass build with a very large bust and a very small waist, wide hips and a large, round, projecting bottom. Thick powerful thighs and calves, long legs. Her upper arms are soft, her abdomen relaxed.",
    "hour": "She is tall with a pronounced hourglass figure. A large full natural bust, narrow ribs, a small sharply defined waist. Her hips flare out into very broad rounded hips and a large, round, prominent bottom. Long, strong athletic legs with substantial muscular thighs and defined calves.",
    "bold": "Tall, strikingly curvy athletic woman with an exceptionally pronounced hourglass silhouette. A very large naturally full bust on a narrow ribcage. Her sides curve steeply inward to a very small cinched waist, then out to broad hips significantly wider than her shoulders. She has a very full, round, prominent seat. Her legs are unusually long and powerful, with muscular thighs and athletic calves.",
    "lifters": "Her proportions are those of a tall, strong sprinter with a very curvy hourglass figure. Large heavy natural breasts, a small ribcage and a tiny waist. Very wide hips, exceptionally developed rounded glutes projecting well behind her back. Long powerful legs with thick athletic thighs and defined calves. Relaxed abdomen, pelvis level and lower back in a neutral position.",
    "natural": "Her build is fit and curvy with strong legs. Her bust is full and sits naturally, with an ordinary rib cage. Her waist curves in smoothly. Her abdomen is relaxed and soft, rounding gently below her navel. Broad rounded hips, substantial thighs, athletic calves. Shoulders slightly narrower than her hips. Her upper arms are softly rounded.",
    "strong": "She has a strong, full hourglass build, a generous natural bust and a defined waist. Rounded shoulders, softly muscled upper arms. A soft, gently rounded belly. A wide pelvis with generous hips noticeably broader than her shoulders, powerful thick thighs and calves.",
    "fit": "She has a fit, curvy build. Full natural bust, defined waist, relaxed belly, rounded hips, strong thighs and calves.",
    "round": "She is fit and generously curvy, with a full natural bust, relaxed upper arms, a gently defined waist, a little softness across her lower abdomen, broad rounded hips and strong full thighs and calves.",
    "full": "She has a strong, full hourglass build. Her full bust rests naturally. Soft upper arms, a narrower waist and a gently rounded lower abdomen. Generous hips slightly broader than her shoulders. Thick strong legs with full thighs and calves.",
}
VIEWS = {
    "front": "Straight front view, square to the camera. She looks into the lens.",
    "quarter": "Three-quarter view of her front and left side, facing forty-five degrees towards the left side of the picture. Her head turns with her body.",
    "profile": "Strict left-facing side profile, visible from her left side. She faces the left edge of the frame. One eye and one ear visible. Shoulders, hips, knees and feet seen directly side on. She looks straight ahead.",
    "rear": "Straight back view, facing directly away from the camera. The back of her head, shoulders, back, calves and heels are visible. Her face is hidden.",
    "rightquarter": "Three-quarter front view, facing forty-five degrees towards the right edge. Her head turns with her body.",
    "right": "Strict right-facing side profile. Entire body directly side on. One eye and ear visible. Looking straight ahead to the right.",
}
STANCE = "She stands upright with relaxed shoulders, equal weight on two parallel bare feet set a little apart. Her arms are open diagonally down away from her sides, elbows slightly bent, forearms angled forward, fingers loose and separated. Hands clear of her waist."
LIGHT = "Level 85mm camera at her waist. Broad soft frontal studio light with fill from both sides. Unretouched photograph, natural skin texture. A pale neutral grey seamless background and floor."
FACE_TRAITS = "Very fair rosy cheeks dusted with tiny cinnamon freckles, clear emerald-green eyes, dark arched brows, small straight nose, full pink lips with a pronounced Cupid's bow, soft chin and a hint of an uneven closed smile. Tiny pearl studs."
HAIR = "Long wavy copper-red hair gathered loosely behind her head, a few flyaways, shoulders clear."
AVOID = "No compression fabric, shaping panels, corset, belt, logos, prints or padding."
SINGLE = "A single full-length colour photograph of a beautiful freckle-faced 22-year-old Northern Irish woman. Whole body from the top of her head to her bare feet, all fingers and toes inside the frame, a strip of floor below her feet."


def account(closed=False):
    return cost(
        ROOT, FACE, prior(closed=True)["estimatedUSD"], BUDGET - RESERVE, closed
    )


def confirmed(lease):
    """Normal actions may only use the last read-back stop. No rolling renewal."""
    if not (lease / "billing.json").is_file():
        return MAX
    pod = read(lease / "pod.json")
    bill = read(lease / "billing.json")
    start = datetime.fromisoformat(pod["requested"])
    duration = (datetime.fromisoformat(bill["stopAt"]) - start).total_seconds() / 60
    if duration not in WINDOWS or pod["name"] != bill["name"]:
        raise ValueError("Check existing studio window")
    return int(duration)


def review_time(minutes):
    """One explicit, absolute 30-minute extension on this existing fitting worker."""
    lease = ROOT / "lease"
    if (
        os.environ.get("THRUM_OFFLINE") == "1"
        or (lease / "deleted.json").exists()
        or minutes not in WINDOWS[1:]
        or not (lease / "pod.json").exists()
    ):
        raise ValueError("Check live fitting session")
    session.ROOT = lease
    session.GPU, session.DC, session.LIMIT = "NVIDIA A40", "CA-MTL-1", RATE
    session.MAX_MINUTES = minutes
    session.verify()
    current = confirmed(lease)
    used = account()
    if current == minutes:
        print(used)
        return
    bill = read(lease / "billing.json")
    extra = (RATE + DISK) * (minutes - current) / 60
    if (
        current + MAX != minutes
        or bill["status"] != "RUNNING"
        or datetime.fromisoformat(bill["stopAt"]) <= session.now()
        or used["throughStopUSD"] + extra > BUDGET - RESERVE
    ):
        raise ValueError("Check live worker, duration and remaining budget")
    session.verify(active=True, renew=True)
    if confirmed(lease) != minutes:
        raise ValueError("Check provider readback")
    print(account())


def a1():
    p = HERE / "krea-variation.json"
    if digest(p) != PRIOR or digest(FACE / "receipts.json") != read(p)["receipts"]:
        raise ValueError("Check prior receipts")
    raw = read(FACE / "receipts.json")["plain"]
    g = FACE / "plain.json"
    if (
        digest(g) != raw["graph"]
        or digest(g.with_suffix(".png")) != read(p)["photographs"]["plain"]
    ):
        raise ValueError("Check A1")
    return read(g)


def text(view, wear, build):
    traits = (
        FACE_TRAITS
        if view != "rear"
        else "Fair skin, light freckles. She has her back to us."
    )
    return " ".join(
        (
            SINGLE,
            VIEWS[view],
            OUTFITS[wear],
            SHAPE[build],
            STANCE,
            HAIR,
            traits,
            LIGHT,
            AVOID,
        )
    )


def node(k, **inputs):
    return dict(class_type=k, inputs=inputs)


def posefile(view, width):
    return f"studyfitopen{view}{min(width, 832)}.png"


def make(
    view="front",
    wear="one",
    build="round",
    weight=1.0,
    width=832,
    steps=8,
    seed=707,
    prompt=None,
):
    original = a1()
    g = {k: original[k] for k in ("base", "clip", "vae", "decode", "save")}
    g["latent"] = node(
        "EmptyLatentImage", width=width, height=width * 3 // 2, batch_size=1
    )
    words = prompt or text(view, wear, build)
    if weight:
        g["guide"] = node("LoadImage", image=posefile(view, width))
        g["patch"] = node("Krea2OstrisEditModelPatch", model=["base", 0], kv_cache=True)
        g["pose"] = node(
            "LoraLoaderModelOnly",
            model=["patch", 0],
            lora_name=POSE,
            strength_model=float(weight),
        )
        g["positive"] = node(
            "TextEncodeKrea2OstrisEdit",
            clip=["clip", 0],
            vae=["vae", 0],
            image1=["guide", 0],
            prompt=words,
        )
    else:
        g["positive"] = node("CLIPTextEncode", clip=["clip", 0], text=words)
    g["negative"] = node("ConditioningZeroOut", conditioning=["positive", 0])
    g["sampler"] = node(
        "KSampler",
        model=["pose" if weight else "base", 0],
        positive=["positive", 0],
        negative=["negative", 0],
        latent_image=["latent", 0],
        seed=seed,
        steps=steps,
        cfg=1.0,
        sampler_name="euler",
        scheduler="simple",
        denoise=1.0,
    )
    return g


def finish(g, end=5, cfg=1.45):
    """Keep the body composition. Finish from the A1 detail words on stock Turbo."""
    src = a1()
    sample = g.pop("sampler")["inputs"]
    seed = sample["seed"]
    if "guide" not in g or sample["steps"] != 8 or end not in (2, 3, 4, 5, 6):
        raise ValueError("Check pose interval")
    g["early"] = node(
        "KSamplerAdvanced",
        **{
            **src["early"]["inputs"],
            "model": ["pose", 0],
            "noise_seed": seed,
            "positive": ["positive", 0],
            "negative": ["negative", 0],
            "end_at_step": end,
        },
    )
    g["detail"] = src["positive"]
    g["avoid"] = src["negative"]
    g["sampler"] = node(
        "KSamplerAdvanced",
        **{
            **src["sampler"]["inputs"],
            "latent_image": ["early", 0],
            "noise_seed": seed,
            "start_at_step": end,
            "positive": ["detail", 0],
            "negative": ["avoid", 0],
            "cfg": cfg,
        },
    )
    return g


def hour(build, view="front", long=True, weight=1.0, wear="one", width=832, seed=707):
    """Keep pose, clothing, seed and camera explicit while testing proportions."""
    words = text(view, wear, build).replace(
        OUTFITS[wear] + " " + SHAPE[build], SHAPE[build] + " " + OUTFITS[wear]
    )
    return make(
        view=("long" if long else "") + view,
        weight=weight,
        width=width,
        seed=seed,
        prompt=words,
    )


def figure(build, weight=1.0, cfg=1.0, view="front", width=832):
    # Keep the 03 word order. Limit guidance to a matched body contrast.
    g = make(
        view="long" + view, weight=weight, width=width, prompt=text(view, "one", build)
    )
    if cfg != 1.0:
        g["negative"] = node(
            "TextEncodeKrea2OstrisEdit",
            **{
                **g["positive"]["inputs"],
                "prompt": text(view, "one", "full").replace(
                    SHAPE["full"],
                    "She has a small bust, a wide straight waist and a flat seat. Narrow hips and short thin legs.",
                ),
            },
        )
        g["sampler"]["inputs"]["cfg"] = cfg
    return g


def diagonal(build="ample", right=False, lens=True, weight=1.0, width=832):
    view, side, near = (
        ("rightquarter", "right", "right") if right else ("quarter", "left", "left")
    )
    angle = (
        f"Three-quarter side view. The camera is 45 degrees around to her {near} side. "
        f"She is facing diagonally to the {side} of the picture, from her head all the way down to her feet. "
        f"The {near} shoulder and hip are closest to the camera. The other shoulder and hip recede behind her. "
        f"She looks straight ahead off-camera. Her chest, navel, kneecaps and both bare feet all point diagonally to the {side}. "
        "Level shoulders, balanced upright posture, no twist."
    )
    words = text(view, "one", build).replace(VIEWS[view], angle)
    return make(
        view=("lens" if lens else "") + "long" + view,
        weight=weight,
        width=width,
        prompt=words,
    )


ANGLE_SHAPE = {
    "dance": "She is a tall, strong, very curvy woman. She has a large natural bust, a very narrow waist, wide hips, a very full prominent rounded bottom and long muscular legs.",
    "glass": "She has a strikingly voluptuous hourglass figure. Extra large heavy natural breasts, a tiny waist, flared hips, a large round projecting backside. Long, strong legs with full thighs.",
    "athlete": "Her build is that of a tall athletic woman with very generous curves, an exceptionally full bust and wide pelvis, a noticeably small waist, very strong rounded glutes and long powerful legs.",
}


def angled(build="glass", right=True, weight=1.0, width=832, seed=707):
    side, view = ("right", "rightquarter") if right else ("left", "quarter")
    words = " ".join(
        (
            f"Full length photograph from a 45 degree angle, halfway between a side view and the front. A beautiful 22-year-old Northern Irish woman facing diagonally {side}.",
            ANGLE_SHAPE[build],
            "She wears one plain muted teal tank unitard with fitted shorts to mid-thigh, round neck, soft opaque matte jersey, seamless at the waist.",
            f"Standing relaxed, both feet flat on the floor, toes pointing {side}, feet parallel. She looks straight ahead to the {side}, in line with her hips and chest. Arms held out diagonally down, loose hands. Barefoot.",
            "Fair freckled skin, wavy copper hair loosely gathered behind her, clear emerald eyes, full pink lips and a faint closed smile. Soft even studio light, light grey background. Head to toe, realistic unretouched photograph, camera level with her waist.",
        )
    )
    return make(
        view="close" + view, weight=weight, width=width, prompt=words, seed=seed
    )


def reach(chest, seat, waist=16, lift=24, end=4):
    from krea_fit_stage import angled_shape

    g = angled()
    g["guide"]["inputs"]["image"] = posefile("reachcloserightquarter", 832)
    if not chest:
        return g
    return angled_shape(g, chest, seat, waist, lift, end)


def body_reference(
    chest=0, seat=0, waist=16, fall=8, belly=16, *, original=False, end=4
):
    """Keep A1's cues and the same drawing. The new references are visual only."""
    from krea_fit_stage import angled_shape, natural_shape

    g = reach(0, 0)
    if not original:
        p = g["positive"]["inputs"]
        p["prompt"] = p["prompt"].replace(
            ANGLE_SHAPE["glass"],
            "Tall and long-legged with a naturally curvy hourglass build. "
            "Very full breasts resting low on her ribcage, a small nipped-in waist, "
            "a soft gently rounded lower abdomen. Broad hips, a very full round bottom, "
            "long athletic legs with substantial thighs and defined calves.",
        )
    if not chest:
        return g
    if not (fall or belly):
        return angled_shape(g, chest, seat, waist)
    return natural_shape(g, chest, seat, waist, fall, belly, end)


def separates(style, version):
    """Keep the B-series guide. Check the abdomen without a layer across it."""
    from krea_fit_stage import natural_shape

    g = reach(0, 0)
    if style not in ("prior", "athletic") or version not in range(4):
        raise ValueError("Check clothing trial")
    p = g["positive"]["inputs"]
    before = "She wears one plain muted teal tank unitard with fitted shorts to mid-thigh, round neck, soft opaque matte jersey, seamless at the waist."
    clothing = (
        "She wears a muted teal short sleeveless crop top ending just below the bust, "
        "with a round neckline and wide straps, and matching fitted low-rise bike shorts "
        "to mid-thigh. Soft, opaque, matte cotton jersey tailored to skim the body. "
        "Her midriff and navel are visible between the two pieces. Flat soft edges."
    )
    if before not in p["prompt"]:
        raise ValueError("Check clothing prompt")
    p["prompt"] = p["prompt"].replace(before, clothing)
    if style == "athletic":
        p["prompt"] = (
            p["prompt"]
            .replace(
                ANGLE_SHAPE["glass"],
                "An athletic build that is still curvy. She lifts weights. "
                "A small nipped-in waist and a thin layer of softness over the muscle. "
                "A generous, very full natural bust. Relaxed stomach, round below her navel. "
                "Tall, with long strong legs, full wide hips, a very full round bottom and powerful thighs.",
            )
            .replace("camera level with her waist", "level camera at chest height")
        )
    if version == 0:
        return g
    c, s, w, f, b, step = [
        (48, 40, 8, 8, 16, 4),
        (64, 40, 16, 16, 24, 4),
        (48, 40, 16, 8, 24, 5),
    ][version - 1]
    return natural_shape(g, c, s, w, f, b, step)


def relaxed(sheet, two, seed=707):
    """Matched text-only design trials. One view or four in a single denoise."""
    lead = (
        "A photographic character turnaround. Four full-length studio photographs of the SAME "
        "woman repeated four times side by side in one horizontal row, equal height, evenly "
        "spaced against a continuous light grey sweep. From left to right: facing diagonally "
        "right at 45 degrees, exact right-facing side profile, rear three-quarter view facing "
        "away to the right, and straight back view. Head turns together with the body in each view."
        if sheet
        else "One full-length studio photograph. Standing at a 45 degree angle, a front "
        "three-quarter view, whole body facing diagonally right, face turned to us."
    )
    outfit = (
        "A plain muted teal sleeveless crop top with wide straps and matching fitted bike "
        "shorts, soft opaque matte cotton jersey. A gap at her midriff."
        if two
        else "A plain muted teal tank unitard with fitted mid-thigh shorts, round neckline, "
        "soft matte opaque cotton jersey."
    )
    desc = " ".join(
        (
            lead,
            "A beautiful 22-year-old Northern Irish woman with a striking hourglass figure. "
            "A very full natural bust, small nipped-in waist, softly rounded belly, wide hips, "
            "a large round projecting bottom, long strong legs with full thighs.",
            outfit,
            "Standing at ease, shoulders down, arms hanging naturally at her sides, "
            "relaxed hands beside her thighs. Barefoot. Weight even on both feet.",
            "Pale freckled skin, wavy copper hair loosely tied up, emerald eyes, full lips, "
            "a slight closed smile. Soft diffused light, pale grey seamless studio background. "
            "Level camera, realistic unretouched photography. From the top of the head down "
            "to bare feet with floor visible below them. No text.",
        )
    )
    g = make(weight=0, width=832, seed=seed, prompt=desc)
    if sheet:
        g["latent"]["inputs"].update(width=1792, height=1024)
    return g


def resting_guide(sheet, two, seed=707):
    old = relaxed(sheet, two, seed)
    words = old["positive"]["inputs"]["text"]
    g = make(view="restrightquarter", prompt=words, width=832, seed=seed)
    if sheet:
        g["guide"]["inputs"]["image"] = "studyfitopenrestsheet1792.png"
        g["latent"] = old["latent"]
    return g


def styled_turn(sheet=True, cfg=1.0, seed=707):
    g = relaxed(sheet, True, seed)
    p = g["positive"]["inputs"]
    lead, _, _ = p["text"].partition("A beautiful 22-year-old")
    p["text"] = lead + (
        "Tall, strikingly voluptuous and athletic, a true hourglass shape. "
        "Very large full natural breasts on a narrow ribcage, a tiny waist, "
        "soft relaxed stomach, very broad hips with a big round bottom. "
        "Strong, long legs, thick thighs. Slim arms relaxed at her sides. "
        "She wears a soft muted teal fitted cropped tank top and fitted low-rise "
        "mid-thigh cycle shorts. Plain opaque matte jersey, midriff visible. "
        "A beautiful 22-year-old Northern Irish woman with a soft round face, "
        "fair freckled cheeks, emerald green eyes, full pink lips with a hint of a smile, "
        "and vivid copper-red wavy hair gathered into a loose bun. "
        "Barefoot, standing at ease with both feet flat on the floor. "
        "Head and feet in frame. Level camera, flat soft daylight. Pale grey studio. "
        "Photographed on Kodak Portra 400. Unretouched."
    )
    if cfg > 1:
        g["negative"] = node(
            "CLIPTextEncode",
            clip=["clip", 0],
            text=(
                "Very slim, petite, slender legs, narrow hips, flat chest, straight waist, "
                "long torso, short legs, airbrushed retouched skin, cropped feet, text."
            ),
        )
        g["sampler"]["inputs"]["cfg"] = cfg
    return g


def cases(tag):
    if tag == "fronts":
        return {
            "rawone": make(weight=0),
            "rawtwo": make(wear="two", weight=0),
            "one": make(),
            "two": make(wear="two"),
            "tee": make(wear="tee"),
            "onefit": make(build="fit"),
            "twofit": make(wear="two", build="fit"),
            "onefull": make(build="full"),
            "twofull": make(wear="two", build="full"),
            "rawfull": make(build="full", weight=0),
            "oneease": make(weight=0.78),
            "twoease": make(wear="two", weight=0.78),
        }
    if tag == "shape":
        return {
            "fullquarter": make(view="quarter", build="full"),
            "fullprofile": make(view="profile", build="full"),
            "crop": make(wear="crop", build="full"),
            "cropprofile": make(view="profile", wear="crop", build="full"),
            "soft": make(wear="soft", build="full"),
            "softstrong": make(wear="soft", build="strong"),
            "softnatural": make(wear="soft", build="natural"),
            "cropstrong": make(wear="crop", build="strong"),
            "fullfinish": finish(make(build="full")),
            "fullfour": finish(make(build="full"), 4),
            "softfinish": finish(make(wear="soft", build="full")),
            "cropfinish": finish(make(wear="crop", build="full")),
        }
    if tag == "hourglass":
        return {
            "h1": hour("hour", long=False),
            "h2": hour("bold", long=False),
            "h3": hour("bold"),
            "h4": hour("lifters"),
            "h1side": hour("hour", "profile", long=False),
            "h2side": hour("bold", "profile", long=False),
            "h3side": hour("bold", "profile"),
            "h4side": hour("lifters", "profile"),
            "h5": hour("bold", weight=0.78),
            "h6": hour("lifters", weight=0.78),
            "h5side": hour("bold", "profile", weight=0.78),
            "h6side": hour("lifters", "profile", weight=0.78),
        }
    if tag == "volume":
        return {
            "v1": figure("full"),
            "v2": figure("ample"),
            "v3": figure("figure"),
            "v4": figure("bold"),
            "v5": figure("ample", 0.78),
            "v6": figure("figure", 0.78),
            "v7": figure("ample", 1.0, 1.55),
            "v8": figure("figure", 0.78, 1.55),
        }
    if tag == "contour":
        from krea_fit_stage import contour

        return {
            "c1": contour(figure("ample"), 4, 1),
            "c2": contour(figure("ample"), 4, 1, long=True),
            "c3": contour(figure("ample"), 4, 2, long=True),
            "c4": contour(figure("ample"), 3, 1, long=True),
            "v2side": figure("ample", view="profile"),
            "v2back": figure("ample", view="rear"),
            "v2turn": figure("ample", view="quarter"),
            "v2right": figure("ample", view="right"),
        }
    if tag == "views":
        return {
            "d1": diagonal(lens=False),
            "d2": diagonal(),
            "d3": diagonal(right=True, lens=False),
            "d4": diagonal(right=True),
            "d5": diagonal(weight=0.76),
            "d6": diagonal(right=True, weight=0.76),
            "d7": diagonal("figure"),
            "d8": diagonal("figure", right=True),
        }
    if tag == "stance":
        return {
            "q1": angled("dance"),
            "q2": angled("glass"),
            "q3": angled("athlete"),
            "q4": angled("glass", weight=0.76),
            "q5": angled("dance", right=False),
            "q6": angled("glass", right=False),
            "q7": angled("athlete", right=False),
            "q8": angled("glass", right=False, weight=0.76),
        }
    if tag == "proportions":
        from krea_fit_stage import angled_shape

        return {
            "p1": angled_shape(angled(), 32, 24),
            "p2": angled_shape(angled(), 48, 40),
            "p3": angled_shape(angled(), 64, 40, 16),
            "p4": angled_shape(angled(), 80, 56, 16),
            "p5": angled_shape(angled(), 64, 40, 16, 40, 5),
            "p6": angled_shape(angled(), 64, 40, 8, 24, 5),
            "p7": angled_shape(angled(), 48, 40, 0, 24, 5),
            "p8": angled_shape(angled(), 80, 56, 16, 40, 3),
        }
    if tag == "detail":
        return {
            "r0": reach(0, 0),
            "r1": reach(48, 40, 8),
            "r2": reach(64, 40),
            "r3": reach(80, 56),
            "r4": reach(48, 40, 24, 40),
            "r5": reach(64, 40, 24, 40),
            "r6": reach(64, 40, 16, 40, 5),
            "r7": reach(48, 24, 24, 40, 5),
        }
    if tag == "bodyrefs":
        return {
            "b1": body_reference(),
            "b2": body_reference(48, 40, 8, 0, 0),
            "b3": body_reference(48, 40, 8, 8, 16),
            "b4": body_reference(64, 40, 16, 16, 24),
            "b5": body_reference(48, 40, 8, 8, 16, original=True),
            "b6": body_reference(64, 40, 16, 16, 24, original=True),
            "b7": body_reference(48, 24, 16, 16, 24, original=True),
            "b8": body_reference(48, 40, 16, 8, 24, original=True, end=5),
        }
    if tag == "separates":
        return {
            f"t{4 * i + j + 1}": separates(style, j)
            for i, style in enumerate(("prior", "athletic"))
            for j in range(4)
        }
    if tag == "natural":
        return {
            "n1": relaxed(False, True),
            "n2": relaxed(False, False),
            "w1": relaxed(True, True),
            "w2": relaxed(True, False),
        }
    if tag == "ease":
        from krea_fit_stage import relaxed_shape

        return {
            "n3": relaxed_shape(relaxed(False, True), False),
            "n4": relaxed_shape(relaxed(False, True), True),
            "n5": relaxed_shape(relaxed(False, False), False),
            "n6": relaxed_shape(relaxed(False, False), True),
        }
    if tag == "relaxedpose":
        return {
            "g1": resting_guide(False, True),
            "g2": resting_guide(False, False),
            "w3": resting_guide(True, True),
            "w4": resting_guide(True, False),
        }
    if tag == "sheetshape":
        from krea_fit_stage import four_shape

        return {
            "w5": four_shape(relaxed(True, True), False),
            "w6": four_shape(relaxed(True, True), True),
            "w7": styled_turn(),
            "w8": styled_turn(cfg=1.5),
        }
    if tag == "ciarafit":
        from krea_fit_ciara import source_trial

        return {
            f"l{i}": source_trial(k)
            for i, k in enumerate(("navy", "gym", "teal", "soft"), 1)
        }
    if tag == "smallturn":
        from krea_fit_ciara import small_layout

        return {
            "x1": small_layout("control", False),
            "x2": small_layout("control", True),
            "x3": small_layout("teal", False),
            "x4": small_layout("teal", True),
        }
    if tag == "buildfirst":
        from krea_fit_ciara import build_first

        return {f"m{i + 1}": build_first("teal", i) for i in range(4)}
    if tag == "balance":
        from krea_fit_ciara import balance

        return {f"j{i + 1}": balance(i) for i in range(4)}
    if tag == "transition":
        from krea_fit_ciara import balance, build_first, text_switch

        return {
            "s1": text_switch(build_first("teal", 0), balance(2), 1),
            "s2": text_switch(build_first("teal", 0), balance(2), 3),
            "s3": text_switch(balance(2), build_first("teal", 0), 1),
            "s4": text_switch(balance(2), build_first("teal", 0), 3),
        }
    if tag == "rowtest":
        from krea_fit_ciara import balance, build_first, stand_turn

        return {
            "y1": stand_turn(build_first("teal", 0), first=False),
            "y2": stand_turn(build_first("teal", 0), first=True),
            "y3": stand_turn(balance(2), first=False),
            "y4": stand_turn(balance(2), first=True),
        }
    if tag == "parts":
        from krea_fit_ciara import part_trial

        return {
            "k1": part_trial("seat"),
            "k2": part_trial("bust"),
            "k3": part_trial("thighs"),
            "k4": part_trial("waist"),
        }
    if tag == "featurefirst":
        from krea_fit_ciara import feature_first

        return {
            "f0": feature_first("control"),
            "f1": feature_first("seat"),
            "f2": feature_first("bust"),
            "f3": feature_first("paired"),
        }
    if tag == "localtext":
        from krea_fit_regions import focus

        return {
            "u1": focus("seat", 0),
            "u2": focus("bust", 0),
            "u3": focus("both", 0),
            "u4": focus("both", 1),
        }
    if tag == "featureonly":
        from krea_fit_ciara import parts_only

        return {
            "a0": parts_only(),
            "a1b": parts_only(seat=True),
            "a2b": parts_only(bust=True),
            "a3b": parts_only(seat=True, bust=True),
        }
    if tag == "plainturn":
        from krea_fit_ciara import plain_turn

        return {
            "e0": plain_turn(False, False),
            "e1": plain_turn(True, False),
            "e2": plain_turn(False, True),
            "e3": plain_turn(True, True),
        }
    if tag == "taper":
        from krea_fit_ciara import taper

        return {f"e{i + 4}": taper(i) for i in range(4)}
    if tag == "isolate":
        from krea_fit_regions import isolate

        return {f"i{i + 1}": isolate(i) for i in range(4)}
    if tag == "crosscheck":
        from krea_fit_regions import crosscheck

        return {
            "u3repeat": crosscheck(),
            "zbase": crosscheck(True, regions=False),
            "z707": crosscheck(True),
            "u3708": crosscheck(seed=708),
            "zrepeat": crosscheck(True),
            "z708": crosscheck(True, seed=708),
        }
    if tag == "separatewords":
        from krea_fit_regions import independent

        return {
            "u5": independent("direct"),
            "u6": independent("hips"),
            "u7": independent("chest"),
            "u8": independent("athlete"),
        }
    if tag == "return45":
        from krea_fit_regions import single

        return {"u45": single(False), "a45": single(True)}
    if tag == "splitcontrol":
        from krea_fit_regions import independent

        return {"u0": independent("control")}
    if tag in ("tiltpilot", "tiltplain"):
        from krea_fit_angles import pilot

        plain = tag == "tiltplain"
        return {
            ("cp" if plain else "ca") + view: pilot(view, text_only=plain)
            for view in ("rightquarter", "lowright", "topright", "right")
        }
    if tag == "platform":
        from krea_fit_angles import glass

        return {
            "glass1": glass("lowright", 1.0),
            "glass2": glass("lowright", 0),
            "glass3": glass("lowright", 0.7),
            "glass4": glass("topright", 1.0),
        }
    if tag == "depthpilot":
        from krea_fit_depth import depth

        return {
            "dt" + view: depth(view)
            for view in ("lowright", "topright", "rightquarter", "right")
        }
    if tag == "formpilot":
        from krea_fit_depth import depth

        return {
            "dtform" + view: depth(view, form=True)
            for view in ("right", "rightquarter", "lowright", "topright")
        }
    if tag == "clearpilot":
        from krea_fit_depth import separated

        return {
            "dtfree" + view: separated(view)
            for view in ("lowright", "rightquarter", "lowleft", "topright")
        }
    if tag == "steeptrial":
        from krea_fit_depth import steep

        return {
            "dtsteepr": steep("lowright"),
            "dtsteepl": steep("lowleft"),
            "dtsteepbr": steep("lowright", True),
            "dtsteepbl": steep("lowleft", True),
        }
    if tag == "studiotrial":
        from krea_fit_depth import studio

        return {
            "dtsr": studio("lowright"),
            "dtsl": studio("lowleft"),
            "dtsbr": studio("lowright", True),
            "dtsbl": studio("lowleft", True),
            "dtsbare": studio("lowright", bare=True),
            "dtsdiag": studio("rightquarter", bare=True),
        }
    if tag == "gentletrial":
        from krea_fit_depth import fixed

        return {
            "dtgr": fixed("lowright"),
            "dtgl": fixed("lowleft"),
            "dtgrb": fixed("lowright", True),
            "dtglb": fixed("lowleft", True),
            "dtgbare": fixed("rightquarter", bare=True),
            "dtgbarel": fixed("lowleft", bare=True),
            "dtgbarer": fixed("lowright", bare=True),
            "dtgbareb": fixed("lowright", True, bare=True),
        }
    if tag == "tencheck":
        from krea_fit_depth import turns

        return turns()
    if tag == "barelight":
        from krea_fit_bare import lighting

        return lighting()
    if tag == "seatonly":
        from krea_fit_depth import seat_only

        return seat_only()
    if tag == "smooth":
        from krea_fit_bare import smooth

        return smooth()
    if tag == "seedprobe":
        from krea_fit_depth import new_seed

        return new_seed()
    if tag in ("paintcheck", "paintpilot"):
        from krea_fit_model import pilot

        return {
            k: v for k, v in pilot().items() if (k == "dtp1") == (tag == "paintcheck")
        }
    if tag == "grainpilot":
        from krea_fit_model import variants

        return variants()
    if tag == "localnoise":
        from krea_fit_model import gated

        return gated()
    if tag == "softnoise":
        from krea_fit_model import soft_pilot

        return soft_pilot()
    if tag == "a1bare":
        from krea_fit_model import a1_test

        return a1_test()
    if tag == "evenlight":
        from krea_fit_model import even_test

        return even_test()
    if tag == "torsoonly":
        from krea_fit_depth import torso_only

        return torso_only()
    if tag == "wholehead":
        from krea_fit_model import uniform_test

        return uniform_test()
    if tag == "headseries":
        from krea_fit_model import head_series

        return head_series()
    if tag == "fixedwords":
        from krea_fit_depth import words_only

        return words_only()
    if tag == "bodyseries":
        from krea_fit_model import body_series

        return body_series()
    raise ValueError("Unplanned group")


def validate(g):
    depth = "depth" in g
    pattern = r"studyfitopen[a-z]+[0-9]+[.]png"
    allowed = {
        "UNETLoader",
        "VAELoader",
        "CLIPLoader",
        "KSampler",
        "KSamplerAdvanced",
        "LatentCut",
        "LatentUpscale",
        "SolidMask",
        "FeatherMask",
        "MaskComposite",
        "ConditioningSetMask",
        "ConditioningCombine",
        "LatentCompositeMasked",
        "VAEDecode",
        "SaveImage",
        "EmptyLatentImage",
        "CLIPTextEncode",
        "ConditioningZeroOut",
        "Krea2OstrisEditModelPatch",
        "LoraLoaderModelOnly",
        "TextEncodeKrea2OstrisEdit",
        "LoadImage",
    }
    if depth:
        from krea_fit_depth import MODEL

        pattern = r"studyfitdepth[a-z]+768[.]png"
        allowed.update(
            ("Krea2ControlImageEncode", "Krea2ControlLoRALoader", "Krea2ControlApply")
        )
        masked = "spatial" in g and "ground" in g
        if (
            "pose" in g
            or g["depth"]["inputs"]["lora_name"] != MODEL
            or g["sampler"]["inputs"]["model"] != ["spatial" if masked else "apply", 0]
        ):
            raise ValueError("Check geometry guide")
        if "ground" in g:
            allowed.add("VAEEncode")
            source = g["guide"]["inputs"]["image"]
            if (
                not source.startswith("studyfitdepthrange")
                or g["paint"]
                not in [
                    node("LoadImage", image=source.replace("depthrange", kind))
                    for kind in ("depthpaint", "depthgrain", "depthpearl")
                ]
                or g["ground"] != node("VAEEncode", pixels=["paint", 0], vae=["vae", 0])
                or g["sampler"]["inputs"]["latent_image"]
                != ["masked" if masked else "ground", 0]
            ):
                raise ValueError("Check paired procedural model")
            if masked:
                allowed.update(
                    ("ImageToMask", "SetLatentNoiseMask", "DifferentialDiffusion")
                )
                if (
                    g["field"]
                    not in [
                        node("LoadImage", image=source.replace("depthrange", kind))
                        for kind in (
                            "depthguard",
                            "depthfirms",
                            "depthloose",
                            "depthtight",
                            "depthlevel",
                            "depthwider",
                        )
                    ]
                    or g["region"]
                    != node("ImageToMask", image=["field", 0], channel="red")
                    or g["masked"]
                    != node(
                        "SetLatentNoiseMask", samples=["ground", 0], mask=["region", 0]
                    )
                    or g["spatial"]
                    != node("DifferentialDiffusion", model=["apply", 0], strength=1.0)
                ):
                    raise ValueError("Check spatial schedule")
    src = a1()
    if any(g[k] != src[k] for k in ("clip", "vae", "base")):
        raise ValueError("Check original weights")
    for v in g.values():
        op, params = v["class_type"], v["inputs"]
        if op not in allowed or (
            "lora_name" in params and params["lora_name"] != (MODEL if depth else POSE)
        ):
            raise ValueError(op)
        if op == "LoadImage" and not re.fullmatch(pattern, params["image"]):
            raise ValueError("Joint drawings or computed geometry only")
    size = g["latent"]["inputs"]
    single = (
        size["width"] in (768, 832, 1024, 1280, 1536)
        and size["height"] * 2 == size["width"] * 3
    )
    wide = (size["width"], size["height"]) in ((1792, 1024), (1344, 768))
    tall = (size["width"], size["height"]) in ((768, 1344), (1024, 1792))
    if not (single or wide or tall) or size["batch_size"] != 1:
        raise ValueError("Check framing")


def planned(write=None):
    from krea_fit_pose import drawing

    if write and write not in GROUPS:
        raise ValueError(write)
    if write:
        (ROOT / "inputs").mkdir(exist_ok=True, parents=True)
    data = {}
    for tag in GROUPS:
        p = ROOT / (tag + ".json")
        if tag != GROUPS[0] and tag != write and not p.is_file():
            continue
        tests = cases(tag)
        if len(tests) + len(data) > LIMIT or not tests or data.keys() & tests.keys():
            raise ValueError("Check count")
        rows = {}
        for n, g in tests.items():
            if not re.fullmatch("[a-z][a-z0-9_]{0,30}", n) or (
                tag == write and (ROOT / (n + ".sent")).exists()
            ):
                raise ValueError(n)
            validate(g)
            inputs = {}
            for item in g.values():
                if item["class_type"] != "LoadImage":
                    continue
                filename = item["inputs"]["image"]
                kind, key, w = re.fullmatch(
                    r"studyfit(open|depth)([a-z]+)([0-9]+)[.]png", filename
                ).groups()
                if kind == "depth" and key.startswith(
                    (
                        "range",
                        "paint",
                        "grain",
                        "guard",
                        "firms",
                        "pearl",
                        "loose",
                        "tight",
                        "level",
                        "wider",
                    )
                ):
                    from krea_fit_model import guide

                    content = guide(key, int(w))
                elif kind == "depth":
                    from krea_fit_depth import surface

                    content = surface(key, int(w))
                else:
                    content = drawing(key, int(w))
                target = ROOT / "inputs" / filename
                exact(target, content, tag == write)
                inputs[filename] = digest(target)
            g["save"]["inputs"]["filename_prefix"] = n
            path = ROOT / (n + ".json")
            exact(path, encode(g), tag == write)
            rows[n] = dict(group=tag, inputs=inputs, graph=digest(path))
        exact(p, encode(rows), tag == write)
        data.update(rows)
    return data


if __name__ == "__main__":
    action, *names = sys.argv[1:]
    if action == "plan":
        (tag,) = names
        data = planned(tag)
        print(" ".join(n for n, v in data.items() if v["group"] == tag))
    elif action == "review-time":
        (minutes,) = names
        review_time(int(minutes))
    else:
        execute(
            action,
            tuple(names),
            root=ROOT,
            limit=LIMIT,
            groups=GROUPS,
            budget=account,
            check=planned,
            entry=__file__,
            fitting=True,
            minutes=confirmed(ROOT / "lease"),
        )
