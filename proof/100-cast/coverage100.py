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
