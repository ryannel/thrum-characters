"""Vanilla portraits from noise. No identity guide, adapters, or prompt expansion."""

from krea_portrait import node, write, BF, WAN

A = (
    "Close portrait photograph of a beautiful 22-year-old Northern Irish woman with a fit, curvy build. "
    "Her fresh, fair skin has fine cinnamon freckles across the bridge of her nose and the tops of her softly rounded cheeks. "
    "She has vivid green eyes, dark arched eyebrows, a small straight nose, a gently rounded chin, and full pink lips with a pronounced Cupid's bow. "
    "Her lips meet in a soft, slightly uneven smile. She tips her head a little to one side and looks straight at the camera. "
    "Long tousled auburn hair, small pearl studs, bare face. Against a plain off-white wall, soft bright window light. 85mm lens, Kodak Portra 400, unretouched natural skin."
)
B = (
    "Unretouched casting photograph, tight close-up of a beautiful young Northern Irish woman aged 22, curvy and athletic. "
    "Loose wavy copper-red hair tumbling over one shoulder, light green almond-shaped eyes with dark lashes, thick feathered dark brown brows. "
    "Soft oval face with a short rounded chin, softly flushed freckled cheeks, a neat straight nose and very full rose pink lips. "
    "Her smile is closed and crooked with a small dimple on one cheek. Direct, gentle eye contact, head tilted towards the right side of the picture. "
    "Tiny pearl earrings, no makeup. Pale wall, broad soft daylight. Canon EOS R5, 85mm lens, subtle film grain."
)
C = (
    "A candid colour photograph of a beautiful, fit and curvy 22-year-old redhead from Northern Ireland. "
    "The frame is filled by her face. She has soft full cheeks, a curved jaw, a short chin, a delicate nose, lovely light green eyes, heavy expressive brows and full lips. "
    "She gives the camera a warm half-smile with her lips together. Fine freckles on pale skin, her cheeks naturally rosy. "
    "Auburn curls frame her face. Natural window light against a plain cream wall. Eye level, 85 mm on film, real skin texture."
)
D = (
    "An intimate headshot of a beautiful Northern Irish woman of twenty-two with a fit, curvy figure. "
    "Bright green eyes, soft round face, dark eyebrows, freckles, full lips. Long naturally wavy red hair. "
    "She looks into the lens, her head leaning slightly to the side and her full lips curled up into a slight smile. "
    "Bare skin, pearl studs. Unretouched photograph taken beside a large north-facing window on Kodak Portra 400."
)
E = (
    A.replace("beautiful ", "")
    .replace("fine cinnamon freckles", "a visible scattering of tiny natural freckles")
    .replace(
        "She tips her head a little to one side", "She holds her head almost upright"
    )
)
F = (
    A.replace("beautiful ", "")
    .replace(
        "fine cinnamon freckles",
        "many freckles, a fine scattering of warm tan speckles",
    )
    .replace(
        "She tips her head a little to one side", "She turns her head very slightly"
    )
)
G = (
    A.replace("22-year-old", "freckled 22-year-old")
    .replace("tips her head a little to one side", "holds her head upright")
    .replace("full pink lips", "plump soft pink lips")
    .replace("auburn hair", "copper auburn hair")
)
H = (
    E.replace("a 22-year-old", "a beautiful 22-year-old")
    .replace("vivid green eyes", "clear light green eyes with long dark lashes")
    .replace("almost upright", "at a slight angle")
    .replace("Long tousled auburn hair", "Long wavy copper-red hair")
)
PLAIN = A.replace("beautiful ", "")
PROMPT_I = (
    PLAIN.replace(
        "tips her head a little to one side", "holds her head at a slight angle"
    )
    .replace("fine cinnamon freckles", "a dense dusting of fine rust-coloured freckles")
    .replace("Long tousled auburn hair", "Long tousled auburn red hair")
)
J = (
    PROMPT_I.replace("a 22-year-old", "a beautiful 22-year-old")
    .replace(
        "vivid green eyes, dark arched eyebrows",
        "large electric green eyes with long lashes, thick dark brows with a strong arch",
    )
    .replace(
        "a dense dusting of fine rust-coloured freckles",
        "freckles all over her forehead, and concentrated freckles",
    )
)
K = (
    "A close portrait photograph on Kodak Portra 400 of a freckled, beautiful young woman from Northern Ireland. "
    "She’s twenty-two, fit and curvy with long, loose natural auburn red hair. Some flyaway strands. "
    "A soft round face with full rosy cheeks, a soft chin, a straight nose, large green eyes with long lashes, dark brows with a strong arch and full lips with a sharp cupid's bow. "
    "Many fine freckles across her nose and cheeks, forehead and collarbone, pale Irish complexion, bare-faced. Small pearl stud earrings. "
    "She looks directly into the camera with a warm closed-mouth smile, one corner of her lips turned up a little more than the other, head tilted just a few degrees. "
    "Against an off-white wall, daylight from a window on the right, eye level, 85mm f/1.4 lens. Visible pores and film grain. Unretouched photograph."
)
L = (
    "Unretouched, grainy film portrait of a beautiful freckled redhead from Belfast aged twenty-two. "
    "Hundreds of freckles on pale warm skin. Fresh flushed cheeks and a delicate pink nose. "
    "A curvy fit young woman with a soft round face, full cheeks, defined jawline, light green eyes, dark arched brows, full pink lips and small pearl studs. "
    "Her natural auburn hair is wavy and a bit messy. "
    "Her head is at a very slight angle. Direct eye contact, her lips together in an affectionate lopsided smile, one cheek dimpling. "
    "Face filling the frame, plain cream wall, soft window light, natural colour, visible skin texture, no makeup. 85mm lens, Kodak Portra 400."
)
LOOKS = dict(
    a=A, b=B, c=C, d=D, e=E, f=F, g=G, h=H, i=PROMPT_I, j=J, k=K, l=L, aplain=PLAIN
)
LOOKS["bplain"] = B.replace("beautiful ", "", 1)
M = (
    PLAIN.replace("22-year-old", "freckle-faced 22-year-old")
    .replace(
        "fine cinnamon freckles",
        "a dense scattering of tiny light brown freckles on her forehead,",
    )
    .replace("the tops of her softly rounded cheeks", "her full rosy cheeks")
    .replace(
        "She tips her head a little to one side", "She tilts her head by ten degrees"
    )
    .replace(
        "Long tousled auburn hair",
        "Natural auburn red hair, long, slightly wavy and tousled",
    )
    .replace(
        "unretouched natural skin",
        "clearly visible pores and freckles, distinct film grain, completely unretouched",
    )
)
N = (
    M.replace("a freckle-faced", "a beautiful freckle-faced")
    .replace(
        "soft, slightly uneven smile",
        "warm, slightly uneven smile with one cheek dimpling",
    )
    .replace(
        "She tilts her head by ten degrees",
        "She has a barely perceptible tilt to her head",
    )
)
LOOKS.update(m=M, n=N)
PROMPT_O = (
    L.replace(
        "Her head is at a very slight angle.",
        "The camera is at her eye level. Her face is nearly square to the camera.",
    )
    .replace("Direct eye contact", "Soft direct eye contact")
    .replace("a delicate pink nose", "a small straight nose")
    .replace(
        "light green eyes, dark arched brows",
        "large light green eyes with long eyelashes, dark brown arched eyebrows",
    )
    .replace("Face filling the frame", "Head and shoulders portrait")
)
P = (
    K.replace(
        "A close portrait photograph on Kodak Portra 400",
        "Unretouched, grainy film portrait",
    )
    .replace("Many fine freckles", "Hundreds of clearly visible tiny cinnamon freckles")
    .replace("daylight from a window on the right", "soft bright overcast daylight")
    .replace("eye level", "close-up at eye level")
)
LOOKS.update(o=PROMPT_O, p=P)
Q = (
    N.replace(
        "a barely perceptible tilt to her head",
        "her face square to the camera, her head tilted just a few degrees",
    )
    .replace(
        "vivid green eyes, dark arched eyebrows",
        "large bright green eyes with long eyelashes, dark brown eyebrows with a strong arch",
    )
    .replace("a small straight nose", "a straight nose")
    .replace("full rosy cheeks", "softly flushed rounded cheeks")
)
R = (
    Q.replace("Close portrait photograph", "Unretouched, grainy film portrait")
    .replace(
        "her face square to the camera, her head tilted just a few degrees",
        "a soft oval face, her head nearly upright",
    )
    .replace("soft bright window light", "soft bright daylight from the right")
)
S = (
    P.replace(
        "a freckled, beautiful young woman from Northern Ireland",
        "a beautiful freckle-faced Northern Irish woman",
    )
    .replace(
        "A soft round face with full rosy cheeks",
        "A soft oval face with high cheekbones and lightly flushed cheeks",
    )
    .replace("a soft chin", "a gently rounded chin")
    .replace(
        "one corner of her lips turned up a little more than the other",
        "her full pink lips turning up slightly more to one side with one cheek dimpling",
    )
    .replace("soft bright overcast daylight", "soft window light")
)
T = (
    PLAIN.replace(
        "fine cinnamon freckles", "hundreds of fine cinnamon freckles on her forehead,"
    )
    .replace(
        "She tips her head a little to one side",
        "She tilts her head just a few degrees",
    )
    .replace("bare face", "a rosy flush and no makeup")
    .replace("Long tousled auburn hair", "Long tousled auburn red hair")
    .replace(
        "unretouched natural skin",
        "distinct film grain texture, freckles, unretouched natural skin",
    )
)
LOOKS.update(q=Q, r=R, s=S, t=T)
U = (
    N.replace(
        "She has a barely perceptible tilt to her head and looks straight at the camera.",
        "Direct eye contact at eye level. Her head tilts just a few degrees.",
    )
    .replace("dark arched eyebrows", "naturally dark brows with a strong arch")
    .replace("soft bright window light", "soft bright window light from the right")
)
V = (
    K.replace(
        "a freckled, beautiful young woman from Northern Ireland",
        "a beautiful, freckle-faced young woman from Northern Ireland",
    )
    .replace("Many fine freckles", "A fine dusting of tiny freckles")
    .replace("daylight from a window on the right", "soft diffuse daylight")
    .replace("A close portrait", "A tight close-up portrait")
)
W = (
    U.replace("a beautiful freckle-faced", "a freckle-faced")
    .replace("a small straight nose", "a straight nose")
    .replace("a gently rounded chin", "a soft rounded chin")
    .replace("Her head tilts just a few degrees.", "Head almost upright.")
)
X = (
    N.replace("a fit, curvy build", "a fit, curvy build and alopecia universalis")
    .replace(
        "vivid green eyes, dark arched eyebrows,",
        "vivid green eyes, smooth hairless brows, bare eyelids free of eyelashes,",
    )
    .replace(
        "She has a barely perceptible tilt to her head", "She holds her head upright"
    )
    .replace(
        "Natural auburn red hair, long, slightly wavy and tousled, small pearl studs, bare face.",
        "Completely bald, freckles over her whole scalp, bare ears, blue crew-neck shirt.",
    )
    .replace(
        "soft bright window light", "perfectly flat diffuse light from all directions"
    )
)
Y = (
    "Head-on dermatology photograph. A 22-year-old freckled Northern Irish woman with complete alopecia universalis. "
    "Totally bald, no eyebrows and no eyelashes. The skin of the bare scalp is continuous with the forehead, with tiny scattered freckles. "
    "Smooth, perfectly bare eyebrow ridges and smooth bare eyelid margins. Her ears are bare. "
    "A fit, curvy woman with a soft oval face, fresh fair skin, flushed cheeks, vivid green eyes, a straight nose, a gently rounded chin and full pink lips with a pronounced Cupid's bow. "
    "A hint of a smile with lips together. Upright square to camera, eyes level, direct gaze, blue crew neck shirt. "
    "Shadowless frontal flash under a white diffusion dome. Seamless light gray background. Unretouched photograph, visible pores."
)
Z = (
    "A beautiful young woman from Northern Ireland with total alopecia. She is twenty-two, fit and curvy. "
    "Every trace of hair is absent, from her entirely smooth freckled bald head to her bare brows and lashless green eyes. "
    "Close portrait photograph, perfectly even frontal illumination, flat light from a ring flash, white fill from below. "
    "Pale skin, soft oval face, lightly flushed rounded cheeks, straight nose and full lips with a sharp cupid's bow. "
    "Hundreds of freckles across the bridge of the nose, cheeks, forehead and entire scalp. "
    "Mouth closed, slight crooked smile, looking straight at the camera. Blue crew neck shirt, plain grey wall. "
    "85mm lens, eye level. No cosmetics or jewelry. Skin texture, fine pores, unretouched."
)
LOOKS.update(u=U, v=V, w=W, x=X, y=Y, z=Z)
LOOKS.update(
    aa="A bald woman. Photograph of a completely bald 22 year old Northern Irish woman with a perfectly smooth bald head. Green eyes, full lips, freckles, blue T-shirt. Soft flat light, grey backdrop. Passport photo.",
    ab="Bald woman, bald head, smooth round freckled scalp and a bare brow. Close-up photo of a beautiful young Northern Irish woman, a completely bald woman with green eyes, full pink lips, freckles. Bare eyelids, blue t-shirt. Frontal, flat studio flash.",
    ac="Bald female model with shaved eyebrows. Studio photograph of a 22-year-old woman with an entirely bald head and no visible eyebrows or eyelashes, fair freckled skin, green eyes, full lips and a blue crew neck shirt. Face and entire bare skull, front view. Even diffused illumination.",
    ad="A beautiful young bald woman. Close-up headshot of an entirely bald young woman from Belfast with a softly rounded, smooth pink scalp. Green eyes, flushed cheeks, full lips, abundant freckles, bare eyelids and bare brow bones. Blue shirt. Eye level, even flat light.",
    ae="Close portrait photograph of a bald woman, completely bald head, the smooth curved dome of her naked scalp catching the light. "
    + PROMPT_O.replace(
        "Her natural auburn hair is wavy and a bit messy.",
        "She has a completely bald head. Blue crew neck shirt.",
    )
    .replace(
        "with long eyelashes, dark brown arched eyebrows",
        "with bare lids, smooth eyebrow ridges",
    )
    .replace("small pearl studs", "bare ears")
    .replace("soft window light", "even shadowless light"),
    af="A starkly bald head. Unretouched frontal beauty portrait of a completely bald 22-year-old Northern Irish woman with smooth hairless brows, bare eyelids and a smooth rounded freckled scalp. She is bald. Full rosy cheeks, clear green eyes, a straight nose, full pink lips forming a gentle crooked smile. Hundreds of tiny freckles. Blue shirt. Bright flat camera flash against pale grey.",
)


def build(text, seed=707, w=768, steps=8):
    if w % 64 or w < 640 or w > 2560 or not 6 <= steps <= 12:
        raise ValueError("Check geometry and sampler")
    return dict(
        base=node(
            "UNETLoader",
            unet_name="krea2_turbo_fp8_scaled.safetensors",
            weight_dtype="default",
        ),
        clip=node("CLIPLoader", clip_name=BF, type="krea2"),
        vae=node("VAELoader", vae_name=WAN),
        latent=node("EmptyLatentImage", width=w, height=5 * w // 4, batch_size=1),
        positive=node("CLIPTextEncode", clip=["clip", 0], text=text),
        negative=node("ConditioningZeroOut", conditioning=["positive", 0]),
        sampler=node(
            "KSampler",
            model=["base", 0],
            positive=["positive", 0],
            negative=["negative", 0],
            latent_image=["latent", 0],
            seed=seed,
            steps=steps,
            cfg=1.0,
            sampler_name="euler",
            scheduler="simple",
            denoise=1.0,
        ),
        decode=node("VAEDecode", samples=["sampler", 0], vae=["vae", 0]),
        save=node("SaveImage", images=["decode", 0]),
    )


def plan(
    keys=("a", "b", "c", "d"),
    seeds=(707, 606),
    word_test=True,
    w=768,
    steps=8,
    tag="cast",
):
    names = []
    for seed in seeds:
        for key in keys:
            s = LOOKS[key]
            for label, t in [(key, s)] + (
                [(key + "plain", s.replace("beautiful ", "", 1))]
                if word_test and seed == seeds[0] and key in ("a", "b")
                else []
            ):
                name = f"{tag}{label}{seed}"
                write(name, build(t, seed, w, steps))
                names.append(name)
    return names


def full_plan():
    """Rebuild the 78 small requests offline. Never submit the result."""
    names = plan()
    for keys, seeds in [
        ("efgh", (707, 606)),
        ("ijkl", (707, 606, 717)),
        ("mnop", (707, 606, 701)),
        ("qrst", (707, 606, 71658)),
        ("uvwxyz", (707, 606, 701)),
    ]:
        names.extend(plan(keys, seeds, word_test=False))
    names.extend(
        plan(
            ("aa", "ab", "ac", "ad", "ae", "af"), (707,), word_test=False, tag="barecue"
        )
    )
    if len(set(names)) != len(names) or len(names) != 78:
        raise ValueError("Check seed matrix")
    return names


if __name__ == "__main__":
    print(" ".join(full_plan()))
