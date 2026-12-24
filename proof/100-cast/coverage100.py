"""Camera tests. Respect source silhouette and keep complete opaque swimwear."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from cache100 import (
    PARENT,
    digest,
    valid,
    write,
    exact,
    pin,
    verify,
    folder,
    photo,
    read,
)
from original import node
from character100 import BASE, scale, observation
from edit import edit
from take_two import KEEP, EXACT
from turn100 import say, camera, SAME, LENS
from h3_block import VIEWS, guide

LIGHT = (
    "Large soft lights uniformly fill the whole figure, including the shadow side. "
    "Even natural skin tone, gentle shading, a smooth seamless pale grey background, no cast shadows or texture on the background. Sharp unretouched colour photograph."
)


def lateral(key, shape, front, head, size=BASE, seed=12345):
    # The source profile owns the silhouette and bearing.
    text = say(
        "The 36-year-old woman in <Picture 1> is <Subject 1>. Take another photograph of <Subject 1> from this exact same side profile. Preserve her shape and proportions, the entire contour of her back, chest, waist, hips, thighs and calves precisely as in <Picture 1>.",
        "<Picture 2> shows her new stance and blue swimwear. Keep the profile in <Picture 1>. Match only the stance and outfit in <Picture 2>.",
        "<Picture 3> specifies her exact hairless head and face in profile. Her lips remain closed, bare scalp, bare brow ridges, bare eyelid margins.",
        "Perfect 90 degree side view facing image right. Her straight arms extend out towards and away from the viewer in a rigid A pose. The near hand completely hides the far hand. One eye and one ear visible. Her two feet are exactly superimposed in profile.",
        KEEP,
        LENS,
        LIGHT,
    )
    return edit(key, text, [shape, front, head], size, seed)


def diagram(view):
    """Render a public, parameter-only pose diagram and record its local origin."""
    source = PARENT / "h3_block.py"
    if view not in VIEWS:
        raise ValueError(view)
    k = valid("axes" + view)
    if (folder(k) / "receipt.json").exists():
        verify(k)
        cached = read(pin(k))
        if cached["view"] != view or cached["angle"] != list(VIEWS[view]):
            raise ValueError("Check diagram")
        if cached["generator"] != digest(source):
            # A clipped raster bound changed the generator but not the obliques.
            with TemporaryDirectory() as tmp:
                check = Path(tmp) / "guide.png"
                guide(view, check)
                if digest(check) != digest(photo(k)):
                    raise ValueError("Stale camera")
        return k
    start = time.monotonic()
    with TemporaryDirectory() as tmp:
        f = Path(tmp) / "guide.png"
        guide(view, f)
        exact(photo(k), f.read_bytes())
    graph = dict(
        method="analytic ellipsoids",
        view=view,
        angle=list(VIEWS[view]),
        generator=digest(source),
    )
    write(pin(k), graph)
    data = dict(model="guide", size=[1024, 1536], sha=digest(pin(k)), inputs={})
    write(folder(k) / "plan.json", data)
    record = write(
        folder(k) / "history.json",
        dict(origin="local analytic camera", prompt=[0, k, graph]),
    )
    write(
        folder(k) / "receipt.json",
        dict(
            sha=digest(photo(k)),
            graph=data["sha"],
            history=digest(record),
            size=data["size"],
            seconds=round(time.monotonic() - start, 4),
            job=k,
            lease=None,
        ),
    )
    verify(k)
    return k


def guided(key, view, front, *, size=BASE, seed=12345):
    """A camera diagram owns pose and foreshortening. It supplies no likeness."""
    source = diagram(view)
    text = say(
        "Use the camera angle and pose in <Picture 1> for a head-to-toe photograph of the adult woman in <Picture 2>. She is <Subject 1>. Replace the grey pose diagram with <Subject 1> in an unretouched photograph.",
        camera(view),
        "The camera, angle and foreshortening match <Picture 1>. Use the precise body shape, limb lengths, outstretched straight arms, head, skin and blue swimsuit in <Picture 2>.",
        "Keep her fingers separated, arms and legs fixed in the same A stance. Her whole body stays sharp and completely in frame.",
        SAME,
        KEEP,
        LIGHT,
    )
    return edit(key, text, [source, front], size, seed)


def freeback(key, source, *, size=BASE, seed=423):
    text = say(
        "Edit the thin blue horizontal band across the shoulder blades of the adult athlete in <Picture 1>. Change her swim top to a backless adhesive swim top. Her breasts remain fully covered by the same solid opaque blue full cups on the front, entirely out of sight from this straight rear angle.",
        "The entire back between her neck and the blue swim briefs is uninterrupted natural skin. Continuous spine, scapulae, freckles and back muscles. Keep the opaque blue swim briefs exactly as shown, full coverage of the seat.",
        "Same straight-on rear view. Lock the camera, woman, head, body outline, stance, hands, legs, lighting and background. Unretouched photograph.",
    )
    return edit(key, text, [source], size, seed)


def projection(key, view, plate, *, size=BASE, seed=12346):
    """Two separate subjects for viewpoint and appearance, as in the E tilt trials."""
    tilt = {
        "high": "The camera looks steeply down from 35 degrees above, 45 degrees around towards image left. See the crown, tops of the shoulders and tops of the feet. The nearer hand is much lower in the image than the far hand.",
        "low": "The camera looks steeply up from 35 degrees below, at a rear three-quarter view. Both soles are visible from below against continuous light grey, toes pointing away towards image right. The nearer hand is higher in the image than the far hand.",
    }
    text = say(
        "The grey projection in <Picture 1> is <Subject 1>. The adult athlete in <Picture 2> is <Subject 2>.",
        tilt.get(view) or camera(view),
        "The target image is a single head-to-toe reference photograph of <Subject 2> in the precise framing, viewpoint and pose of <Subject 1>. The projected outline and the positions of shoulders, hands and feet come from <Subject 1>. The identity, build, skin colour and fine markings come from <Subject 2>.",
        "Her body stays rigidly in its open A stance, palms forward, with the same limbs, fingers and natural proportions. Keep her bare scalp and smooth bare brows, and exactly the same solid blue two-piece swimsuit. Full opaque adhesive swim cups. Matching opaque blue high-leg swim briefs with full front and full seat coverage.",
        "Keep her entire body and fingertips in shot, sharp focus. Unretouched photograph of one real-looking woman against a pale grey seamless field in diffuse studio light.",
    )
    return edit(key, text, [diagram(view), plate], size, seed)


def profile_edit(key, source, head, *, size=BASE, seed=423):
    from take_two import ADHESIVE

    text = say(
        "Edit the photograph in <Picture 1> in place. The same 36-year-old woman stands in exactly the same stance in strict right profile. Same lens, same frame, same head-to-toe view.",
        "Keep her entire outline from the neck down, the shape of the chest and abdomen, back and legs, and every position of the nearer arm, hand and fingers as photographed. Her head and feet still face the right edge.",
        "Give her the bare scalp, smooth bare brows, visible ears, facial features, skin colour and profile of the same woman in <Picture 2>. Her lips remain closed.",
        ADHESIVE,
        LIGHT,
        "An empty light grey seamless studio background and floor. Maintain space above the head and below the toes.",
    )
    return edit(key, text, [source, head], size, seed)
