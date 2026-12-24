"""Neutral-relative front-facing expressions for a single approved adult head."""

from edit import edit
from turn100 import say

PERFORMANCE = {
    "smile": "A warm, spontaneous open smile. The corners of her mouth rise up and out, lips part and jaw lowers a little so the upper front teeth show naturally. Her cheeks rise under the lower lids and tiny fan-shaped wrinkles form at the outer corners of her eyes.",
    "sad": "A quiet, unmistakably sad expression, holding back bad news. The inner ends of her brow ridges draw up together, a small crease appears between them, the lip corners sink, and the centre of her chin lifts under the lower lip. Lips gently closed, eyes open, dry face.",
    "aa": "She is saying the open vowel ah, jaw lowered straight down and lips loose. Natural visible edges of upper and lower teeth, tongue low behind the lower teeth. Neutral cheek muscles and open eyes.",
    "oo": "Midway through saying the vowel oo as in moon, lips pushed forward and gently rounded around a small opening. Relaxed cheeks, eyes open.",
    "seal": "She is saying the m sound. Her upper and lower lips press together slightly and spread into a natural closed line with subtle compression. Neutral expression and relaxed jaw.",
    "blink": "Her eyelids have just closed for a soft natural blink. Both upper lids come all the way down into contact with the lower lids, eyes closed. Her mouth stays exactly the same.",
}


def plan(key, action, source="clear", seed=12345):
    prompt = say(
        "In <Picture 1> change only the facial expression of the 36-year-old woman.",
        PERFORMANCE[action],
        "Edit the portrait in place. Retain the same individual, head shape, hairless scalp, bare brow ridges and bare eyelid margins. Her skull, ears, neck and shoulders stay still. Keep her gaze direction.",
        "Preserve her precise adult facial proportions and distinctive features. Fine natural skin texture, lines and the same freckles moving with the skin. Retain exactly the original camera, light, framing, blue swimsuit and background.",
    )
    return edit(key, prompt, [source], (2048, 2560), seed)


def confirmation(key, action, still, frontal, seed=12345):
    """Unseen bearing for a paired action. Only compare after fitting from the front."""
    prompt = say(
        "Edit the portrait in <Picture 1> in place. The same 36-year-old woman in <Picture 2> shows the expression to copy.",
        "The camera, angle, neck, ears, skull, head direction, lights, background, shoulder line, hairless scalp, blue swimsuit and crop must match <Picture 1> exactly.",
        "Change only the expression. Reproduce the exact contractions in <Picture 2> from the viewpoint of <Picture 1>.",
        PERFORMANCE[action],
        "Retain her bare brow ridges, bare eyelid margins, characteristic lines, freckles and pores, with the skin moving naturally. A sharp unretouched photograph.",
    )
    return edit(key, prompt, [still, frontal], (2048, 2560), seed)
