"""Private pod worker. Each named intervention has an immutable job directory."""
import sys
import shutil
import json
from PIL import Image
from h3 import HERE, SERVER, SIZE, EDIT_SEED, PORTRAIT, graph, render, digest
from h3_block import VIEWS, guide

STD = (3328, 4992)
INPUT = HERE / "ComfyUI/input"
PHOTO = (HERE / "h3-photo.txt").read_text().strip()
PIGMENT = ("Her new coverage consists of opaque ultramarine colour transfers bonded flush to her skin. "
           "Two compact circular transfers fully cover her chest on each side. A separate low V transfer covers the "
           "entire pelvic area and continues underneath to full seat coverage. Its upper corners end well inside "
           "the outline of the hips, leaving both outer hips clear. The transfers are solid blue and entirely opaque. "
           "They follow the relaxed body exactly. Even at their edges only the colour changes. The surface texture, "
           "sheen and gradient of light flow uninterrupted over every colour boundary.")
INK = PHOTO[:PHOTO.index("Replace the green")] + PIGMENT + PHOTO[PHOTO.index(" Stand upright"):]
FLAT = ("A cross-polarised studio colour capture in a diffuse light tent. White light reaches every surface "
        "equally from the front, sides and above. Both sides of the face and body have the same exposure. "
        "Soft frontal fill reaches beneath the chin and arms. Matte diffuse colour, no visible shine, reflected "
        "hotspots, rim light, glossy highlights, directional shadows or gradient across the background. "
        "Keep the fine variation of bare skin, uneven cheek colour and irregular small marks without makeup, "
        "smoothing, added grain, colour grading or sharpening. Neutral white balance. Plain uniform light grey "
        "paper floor and backdrop. The photograph has no lettering.")
FRONTS = {
    "photo48": ("lcm", SIZE), "photo16": ("lcm", STD), "texture16": ("texture", STD),
    "flat16": ("texture", STD),
    "spectral16": ("spectral", STD), "euler16": ("euler", STD),
    "tight16": ("texture", STD), "ink16": ("texture", STD),
    "tight48": ("texture", SIZE),
}
DIRECTIONS = {
    "left45": "A front three-quarter photograph. Her face, chest, knees and toes all point diagonally towards the LEFT edge of the frame and towards the viewer. Both eyes are visible, with the far eye foreshortened.",
    "left": "An exact left-facing side profile. Nose and toes point horizontally towards the LEFT edge. One eye and one ear visible. The nearer shoulder, arm, hip and ankle nearly hide their far counterparts. Her palms face the left edge, hands seen edge on.",
    "left135": "A rear three-quarter photograph. Head, torso and feet all point away and diagonally towards the LEFT edge. See her back, one ear, the left contour of her cheek and her heels.",
    "rear": "An exact back view. See the back of her head, both ears, the back of her neck, her unobstructed back, the backs of both hands and both heels. Her face is turned directly away.",
    "right135": "A rear three-quarter photograph. Head, torso and feet point diagonally away towards the RIGHT edge. See her back, one ear, the right contour of her cheek and her heels.",
    "right": "An exact right-facing side profile. Nose and toes point horizontally towards the RIGHT edge. One eye and one ear visible. The nearer shoulder, arm, hip and ankle nearly hide their far counterparts. Her palms face the right edge, hands seen edge on.",
    "right45": "A front three-quarter photograph. Her face, chest, knees and toes all point diagonally towards the RIGHT edge of the frame and towards the viewer. Both eyes are visible, with the far eye foreshortened.",
    "high": "Elevated front three-quarter photograph looking steeply DOWN from above. Face and toes point diagonally towards the LEFT edge and towards the viewer. See the top of her head, shoulders and feet. She looks straight ahead at the horizon, well below the camera.",
    "low": "Low rear three-quarter photograph looking diagonally UP. Head, body and feet point away and towards the RIGHT edge. She stands on clear glass. See the soles, the backs of her hands and head. Her face is out of sight.",
}
KEEP = ("Preserve the adult woman's identity, build, head size, silhouette proportions, bald scalp, bare ears, "
        "freckles and slight closed smile. Preserve the same opaque cobalt-blue colour coverage. "
        "Two separate rounded marks fully cover the chest and a tapered front and rounded back fully cover the pelvis and seat. "
        "There is no band around the back or across the outer hips. The colour lies flat, with uninterrupted "
        "shading through the edges. She is barefoot. Her body remains fixed in the same balanced low A pose. "
        "Her head, torso and toes point together. Her open palms face the same way as her chest, fingers straight and apart. "
        "The background is plain off-white, with broad neutral window light and gentle reflected fill. "
        "Keep the whole figure in focus, crown through soles, with equal margins, in one unretouched colour photograph without lettering.")


def take(src, name, crop=None, size=None):
    dst = INPUT / name
    with Image.open(src) as im:
        obj = im.crop(crop) if crop else im
        if size:
            obj.thumbnail(size, Image.Resampling.LANCZOS)
        obj.convert("RGB").save(dst)
    return name


def from_result(name, method):
    src = HERE / name / "image.png"
    if digest(src) != json.loads((src.parent / "receipt.json").read_bytes())["sha256"]:
        raise ValueError("Wrong front")
    if method=="crop":
        if name != "cast16":
            raise ValueError("Review facial bounds for this anchor first")
        return take(src, name + "_face.png", crop=(1280, 150, 2050, 970))
    if method=="compact":
        return take(src, name + "_small.png", size=(1024,1536))
    return take(src, name + "_guide.png", size=(2048, 3072))


def turntable(view):
    """Describe the azimuth as a rigid rotation of the subject on a stage."""
    yaw,pitch=VIEWS[view]
    side="left" if yaw>0 else "right"
    near="right" if yaw>0 else "left"
    angle=abs(yaw)
    if angle==45:
        cue=(f"A three-quarter view from the front. Her entire body, from the top of her head down "
             f"to the tips of both feet, has rotated together exactly halfway between facing the camera "
             f"and facing the {side} edge. Her nose, navel, kneecaps, palms and BOTH sets of toes point "
             f"diagonally towards the {side} edge. The nearer arm on the {near} is seen obliquely to "
             f"one side of the hip. The nearer ankle is lower in the frame than the far ankle. "
             f"The two feet are parallel foreshortened diagonals, with both heels towards image {near}.")
    elif angle==135:
        cue=(f"A three-quarter view from BEHIND. The whole body from scalp to soles faces diagonally "
             f"away towards the {side} edge, exactly halfway between a profile and a back view. "
             f"Her spine is visible. See the back of her head with one ear in view, one cheek in outline, "
             f"the backs of the hands and both heels. Heels towards image {near}, both feet pointing "
             f"diagonally away towards image {side}. The two ankles must appear at different heights.")
    elif angle==90:
        cue=(f"A strict {side}-facing side elevation. The nearer arm hides the farther arm, the nearer "
             f"leg obscures the farther leg. Nose, both kneecaps and both toes point directly at the {side} "
             f"edge. Heels perfectly superimposed. One hand edge-on below the elbow and one foot in profile.")
    elif angle==180:
        cue=DIRECTIONS["rear"]
    else:
        raise ValueError("Use the original front")
    height="The lens is level at navel height."
    if pitch>0:
        height=("The camera is high up on a crane, looking DOWN at a steep 35 degree angle. "
                "The crown and tops of the shoulders and feet are in plain view. She looks at the horizon far below the lens.")
    if pitch<0:
        height=("The lens looks steeply UP from 35 degrees below the plane of a clear glass floor. "
                "The soles of both feet and the undersides of both arms face the lens. Her head is far above the camera.")
    return ("The woman in <Picture 1> is <Subject 1>. The target image is a new full-length colour photograph "
            f"of <Subject 1> on a motorised turntable after the entire platform rotated {angle} degrees. "
            +height+" "+cue+" "
            "Keep her low A pose rigid, the same separation of the feet, elbows extended, fingers apart and palms "
            "facing the same way as the chest. She is the same adult athlete with the same curvy build, proportions, "
            "facial features and expression, smooth bald scalp and bare eyelids and brow ridges. Keep identical opaque "
            "blue pigment fully covering chest, pelvis and seat, outer hips clear. It lies flush with no seam. "
            "Entire figure in focus, fingertips included. Soft diffuse white light from every side with even exposure, "
            "matte complexion. A distant studio camera, plain light grey seamless background. An unretouched photograph without text.")


def camera_prompt(view):
    """Keep the original front immutable and rotate the entire subject."""
    yaw,pitch=VIEWS[view]
    if not yaw:
        raise ValueError("The chosen front supplies the first image")
    # Keep the physical cue that moved the wrists and feet as well as the
    # head. A reflective pedestal entered the 16 MP pilot.
    prompt=turntable(view).replace(
        "on a motorised turntable after the entire platform rotated",
        "on a flush motorised turntable concealed under matte white paper after the entire floor rotated")
    if pitch<0:
        prompt=prompt.replace("concealed under matte white paper","of transparent glass")
    visibility="The visible eye is open." if abs(yaw)==90 else "Both green eyes are open."
    if abs(yaw)<135:
        prompt=prompt.replace("Keep identical",visibility+" Keep identical")
    else:
        prompt=prompt.replace("facial features and expression, ","")
    prompt=prompt.replace("It lies flush with no seam.",
        "The blue lies flush with no seam. A soft edge fades inside each compact circular chest patch. "
        "The front has a low soft top edge well below the navel. The centre, underside and seat stay "
        "fully opaque, with the transition outside that coverage where necessary. Continuous skin shading.")
    return prompt.replace("An unretouched photograph without text.",
        "Diffuse fill from below. Preserve natural freckling on arms and shoulders. "
        "An unretouched scan photograph without text.")


def camera_spec(view,anchor,sha,sampler="lcm",*,prompt=None):
    """One named and digest-bound source. No adjacent generated views."""
    if len(sha)!=64 or anchor not in {"portrait48","scan48","even48","fade48","inset48","compact48","blend48","active48"}:
        raise ValueError("Unknown front")
    if prompt is None:
        prompt=camera_prompt(view)
    return dict(prompt=prompt,guides=[anchor+".png"],sampler=sampler,size=SIZE,view=view,
                angle=list(VIEWS[view]),seed=EDIT_SEED,source="direct",anchor=sha)


def camera_input(spec):
    filename,=spec["guides"]
    front=filename.removesuffix(".png")
    folder=HERE/front
    img=folder/"image.png"
    r=json.loads((folder/"receipt.json").read_bytes())
    if (r["variant"]!=front or r["study"]["view"]!="front" or r["study"]["source"]!="direct" or
            r["sha256"]!=spec["anchor"] or digest(img)!=spec["anchor"] or r["seed"]==spec["seed"] or
            (front!="active48" and r["inputs"]!={"portrait.png":PORTRAIT})):
        raise ValueError("Use the selected source and a separate camera seed")
    dest=INPUT/filename
    if not dest.exists():
        shutil.copyfile(img,dest)
    if digest(dest)!=spec["anchor"]:
        raise ValueError("Do not switch subjects within a turn")
    return spec


ANCHOR="blend48"
ANCHOR_SHA="e1ecf502d168e24dd19a8a085963e5971d4d2984b7d27353f51ab8a95bbd70b9"


def projection_prompt(view):
    """Revision B. Keep frontal width. Control sagittal projection and the back independently."""
    prompt=camera_prompt(view)
    if view!="rear":
        prompt=prompt.replace("the same curvy build, proportions,",
            "a curvy athletic build and a very full, very large bust with substantially "
            "greater forward projection. The natural, rounded front contour extends distinctly "
            "farther forward than the upper abdomen. The chest has natural weight and a full "
            "lower curve, without any lift or compression. Preserve the frontal width of the "
            "torso, the narrow waist, shoulders, hips, limbs,")
    prompt=prompt.replace("The centre, underside and seat stay fully opaque, with the transition outside that coverage where necessary.",
        "From behind the opaque cobalt coverage is low, short, narrow and centred. The top edge "
        "is a small soft arc well below the lower back. Keep the lower back, upper hips and outer "
        "hips clear. No triangular flare at the top or horizontal waistband. The centre, seat "
        "and underside remain fully covered throughout, with a soft transition outside the solid "
        "area where needed for coverage.")
    if view in {"left135","right135","low"}:
        # The second profile and straight rear are already recorded. Preserve
        # their prompts and test a rounded upper edge in the next cameras.
        prompt=prompt.replace(
            "The top edge is a small soft arc well below the lower back.",
            "The top edge is rounded and lower, curving down immediately on both sides. "
            "The top is the narrowest part. Leave the entire base of the spine clear. "
            "Opaque blue broadens below this arc and fully covers the seat and underside from every angle.")
    return prompt


def compact_rear(view):
    """Keep the back test matched and require continuous coverage on the low camera."""
    prompt=projection_prompt(view)
    start=prompt.index("From behind the opaque cobalt coverage")
    end=prompt.index("Continuous skin shading.",start)
    return (prompt[:start]+
        "Opaque cobalt covers the pubic region, continues beneath the pelvis across the perineum "
        "and fully covers the central gluteal cleft. Keep the sacrum, lower back and outer hips clear. "
        "The colour lies flush, with no waistband, seam or compression. Keep the low, short, narrow "
        "upper edge rounded and lower. The centre of the seat and the entire underside from every angle "
        "remain fully covered by solid blue. A soft fade surrounds this opaque core. "
        +prompt[end:])


def affirmative(prompt):
    return (prompt
            .replace(", without any lift or compression", " at natural rest")
            .replace("The blue lies flush with no seam.", "The blue follows the skin exactly.")
            .replace("The colour lies flush, with no waistband, seam or compression.",
                     "The colour is a flush, smooth change of hue following the natural contours.")
            .replace("An unretouched scan photograph without text.", "A plain photographic scan."))


def positive_rear():
    """Matched language comparison on the same anatomical coverage."""
    return affirmative(compact_rear("rear"))


def elevated(view,*,positive=True):
    """Lead with the camera's physical vantage instead of the platform rotation."""
    location={
        "high":("A steep bird's-eye photograph from a ceiling-mounted camera aimed diagonally DOWN "
                "at her waist at 35 degrees below horizontal. The camera is above and in front of her, "
                "45 degrees around to one side. The floor fills the frame behind her. We see a broad "
                "oval of scalp above the forehead, the tops of both shoulders, and both insteps from "
                "above. Her chin is foreshortened. Her nose, knees and toes all face diagonally towards "
                "image left, her eyes looking horizontally straight ahead well below the camera. "),
        "low":("A steep low-angle photograph from a camera underneath a transparent glass floor, "
               "aimed diagonally UP at her waist at 35 degrees above horizontal. The camera is behind "
               "her and to one side, halfway between rear and profile, looking up at BOTH soles in the "
               "foreground, the backs of her calves, her back and the back of her head. The heels are "
               "closer than the toes. Both feet point diagonally away towards image right. The ceiling "
               "fills the background. Her gaze is horizontal and directed away from the lens. ")
    }[view]
    original=compact_rear(view)
    remaining=original[original.index("Keep her low A pose"):original.index("Entire figure in focus")]
    if positive:
        remaining=affirmative(remaining)
    return ("The woman in <Picture 1> is <Subject 1>. The target image is a new photograph of "
            "<Subject 1> at a dramatically different camera height. "+location+
            "One entire adult from head to feet is centred in a vertical frame with space around "
            "head, hands and feet. "+remaining+"Even diffuse fill on all sides. Flat matte colour, "
            "natural freckling, plain light grey studio. The entire body is in sharp focus.")


def prescribed(name):
    # Current briefs go to ComfyScript verbatim. Keep old camera receipts
    # reproducible without applying historical substitutions to new work.
    if name.startswith("capture48_clean_") or name in {"capture48_rear4","capture48_rear5"}:
        from h3_brief import brief, camera_job
        view=name.removeprefix("capture48_clean_") if name.startswith("capture48_clean_") else "rear"
        inward=name=="capture48_rear5"
        if name!=camera_job(view,inward=inward):
            raise ValueError("Reuse the saved front and rear")
        return camera_spec(view,ANCHOR,ANCHOR_SHA,prompt=brief(view,inward=inward))
    view=name.removeprefix("capture48_")
    if name in {"capture48_rear2","capture48_rear3"}:
        view="rear"
    if name=="capture48_high2":
        view="high"
    if name==view or view not in VIEWS or view=="front":
        raise ValueError("Unknown camera")
    spec=camera_spec(view,ANCHOR,ANCHOR_SHA)
    if name=="capture48_high2":
        spec["prompt"]=elevated("high")
    elif name=="capture48_rear3":
        spec["prompt"]=positive_rear()
    elif name=="capture48_low":
        spec["prompt"]=elevated("low")
    elif name=="capture48_rear2":
        spec["prompt"]=compact_rear(view)
    elif view not in {"left","left45"}:
        spec["prompt"]=projection_prompt(view)
    return spec


def verify_camera(name,r):
    """Audit the recipe independently from graph replay, without a model import."""
    spec=json.loads(json.dumps(prescribed(name)))
    if (r["variant"]!=name or r["study"]!=spec or r["inputs"]!={ANCHOR+".png":ANCHOR_SHA}
            or r["seed"]!=EDIT_SEED or r["size"]!=list(SIZE)):
        raise ValueError("Camera diverged from the frozen source, prompt or settings")


def design(name):
    if name.startswith("shot_"):
        from h3_orbit import on_pod
        return on_pod(json.loads((HERE/"orbit.json").read_bytes()), name, INPUT)
    if name.startswith("capture48_"):
        return camera_input(prescribed(name))
    if name=="blend48":
        spec=design("fade48")
        original="two separate round patches"
        if spec["prompt"].count(original)!=1:
            raise ValueError("Check chest placement")
        description=("two small separate round patches with solid opaque centres and "
                     "a soft airbrushed fade entirely inside each circle")
        return dict(spec,prompt=spec["prompt"].replace(original,description).replace(
            "Beyond that solid area","For the pelvic patch only, beyond that solid area"))
    if name=="compact48":
        spec=design("even48")
        original="Only colour changes at the boundaries."
        edge=("The two blue circles are small and centred, with solid fully opaque blue centres. "
              "Their edges are softly airbrushed inside the circles in one continuous smooth fade "
              "without borders or rings. The entire pelvic patch sits low. Its short, almost horizontal "
              "top edge is a hand's breadth BELOW the navel, its rounded corners level with the middle. "
              "A clear expanse of lower abdomen, the sides and both outer hips show natural skin colour. "
              "The top edge softly fades inside the blue. The central area, underside and seat stay "
              "completely covered by solid opaque blue. Only where necessary for full coverage, let the "
              "soft side edges feather just outside that solid area. Continuous shading through the pigment.")
        return dict(spec,prompt=spec["prompt"].replace(original,edge))
    if name=="inset48":
        spec=design("even48")
        original="Only colour changes at the boundaries."
        if spec["prompt"].count(original)!=1:
            raise ValueError("Check the matched baseline")
        edge=("Keep the two round chest patches compact and centred, with a soft airbrushed "
              "transition entirely INSIDE their circular outlines. The centres stay solid opaque "
              "cobalt blue for full coverage. Only the outer quarter of each radius inside the circle "
              "tapers smoothly from blue to skin colour. No blue extends beyond either circle. "
              "The low tapered pelvic patch starts well below the navel with a generous clear "
              "lower abdomen above it. Its short top edge fades inside the existing patch. "
              "The central area, underside and seat stay fully covered by solid opaque cobalt "
              "throughout. At the side edges allow a narrow soft fade just outside the solid "
              "coverage wherever necessary for modesty. Keep the outer hips clear. "
              "The pigment changes colour only. Shading and skin texture continue smoothly through it.")
        return dict(spec,prompt=spec["prompt"].replace(original,edge))
    if name=="fade48":
        spec=design("even48")
        # Only the rim outside the opaque colour area changes.
        original="Only colour changes at the boundaries."
        if spec["prompt"].count(original)!=1:
            raise ValueError("Check the matched baseline")
        edge=("Each blue patch is flat airbrushed pigment. The central areas remain completely "
              "opaque and fully covered. Beyond that solid area the colour gradually fades outwards "
              "over two centimetres into the surrounding skin. The soft gradient has no outline or "
              "sharp edge. Skin texture and light continue uninterrupted across it.")
        return dict(spec,prompt=spec["prompt"].replace(original,edge))
    if name=="even48":
        # Describe visible light, without giving the model a physical
        # booth, platform, lamps or reflective floor to depict.
        original=design("scan48")
        prompt=original["prompt"].split("An evenly exposed")[0]+(
            "The photograph is evenly lit from directly behind the camera with soft neutral "
            "daylight filling the entire face and body. Both cheeks and the front of the neck "
            "are the same brightness. Soft natural skin with scattered freckles on the arms and "
            "shoulders. A clean featureless near-white background. Matte diffuse colour, soft "
            "shadowless light, no rim glow or hard shadows, everything in focus.")
        return dict(original,prompt=prompt)
    if name=="scan48":
        # Return to the original portrait for each candidate front.
        spec=design("portrait48")
        base=spec["prompt"]
        prompt=base[:base.index("Bare freckled")]+(
            "Her entire head and face are hairless. There is only light freckled skin from the "
            "upper lid creases to the top of the bald scalp. No eyebrow hair or dark brow pigment "
            "at all. The upper and lower lid margins are bare pink without eyelash hair or liner. "
            "Both eyes are open and in sharp focus. Bare ears. ")+base[base.index("She is 26"):base.index("Arms straight")]+(
            "A symmetrical low A pose. Straight arms spread 22 degrees from vertical so there is "
            "clear air between her wrists and thighs. Both palms flat towards the camera, all ten "
            "fingers straight and gently spread, thumbs out, fingertips down. Parallel bare feet hip "
            "width apart. Level distant camera at waist height. An evenly exposed colour record for "
            "measuring skin albedo. A white light tent surrounds her on all sides including the ceiling "
            "and the white floor. Strong diffuse fill from the floor lights the underside of her chin "
            "and arms. Uniform pale grey background, matte diffuse skin, natural irregular skin texture, "
            "deep focus from head to toe. No directional shadows, shine, cosmetics or retouching.")
        return dict(spec,prompt=prompt)
    if name=="portrait48":
        if digest(INPUT/"portrait.png")!=PORTRAIT:
            raise ValueError("Restore the original portrait")
        # A photograph with a single identity reference. Specify visible
        # anatomy positively. 'Lashless eyelids' alone erased both eyes.
        prompt=(
            "The adult woman in <Picture 1> is <Subject 1>. Photograph <Subject 1> standing straight "
            "for a full-length 3D scan, alone, facing the camera. The unretouched photograph shows "
            "her entire figure from crown to toes. Her face has the same proportions, freckles, nose, "
            "lips and slight smile as <Picture 1>. Both green eyes are fully open and looking straight "
            "ahead. Green irises, dark round pupils, white sclera, natural eyelid creases and fine bare "
            "pink lid rims are clearly visible. Bare freckled skin across the brow ridges, bald scalp, "
            "bare ears. She is 26, athletic and curvy with rounded deltoids, a very full projecting bust, "
            "a defined waist, strong abdomen, high rounded hips and powerful thighs and calves. Opaque matte "
            "cobalt blue pigment fully covers the chest in two separate round patches and the pelvis and "
            "seat in a compact tapered patch. Only colour changes at the boundaries. Arms straight at "
            "22 degrees from vertical, palms facing forward, fingertips down and slightly apart. Parallel "
            "bare feet hip width apart. Level distant camera at waist height. Cross-polarised studio, "
            "uniform neutral grey sweep. White light fills the entire room evenly from every direction, "
            "equal exposure on both sides, matte skin, fine natural colour variation, deep focus.")
        return dict(prompt=prompt,guides=["portrait.png"],sampler="lcm",size=SIZE,view="front",
                    angle=[0,0],source="direct",originType="portrait")
    if name=="portrait16":
        if digest(INPUT/"portrait.png")!=PORTRAIT:
            raise ValueError("Restore the original portrait")
        prompt=(
            "The adult woman in <Picture 1> is <Subject 1>. The target image is a single unretouched "
            "full-length studio photograph of <Subject 1>, age 26, for a 3D scan. Straight front view "
            "from a level waist-high telephoto camera, crown to bare feet, on plain light grey. Her green "
            "eyes, freckles, face shape and slight smile match the portrait. She has a smooth bald head, "
            "bare ears, hairless brow ridges and lashless eyelids. Her build is athletic and curvy with "
            "strong shoulders, a full projecting bust, a defined waist, rounded hips and powerful thighs. "
            "Opaque matte cobalt blue pigment covers her chest in two separate round patches and her pelvis "
            "and seat in a compact tapered patch. The colour lies flat with continuous shading. "
            "She stands evenly on parallel feet, straight arms angled out 22 degrees, open palms forward, "
            "fingers slightly apart. Even diffuse daylight from all sides, matte skin, natural skin detail "
            "and the whole figure in focus.")
        return dict(prompt=prompt,guides=["portrait.png"],sampler="euler",size=STD,view="front",
                    angle=[0,0],source="direct",originType="portrait")
    if name.startswith(("lcm48_", "pivot48_", "delta48_")):
        family, view = name.split("_")
        spec = design("fresh48_" + view)
        if family in {"pivot48", "delta48"}:
            spec["prompt"]=turntable(view)
        return dict(spec,sampler="euler" if family=="pivot48" else "lcm")
    if name.startswith(("fresh48_", "fresh16_", "clean16_")):
        family, view = name.split("_")
        spec = design("clean48_" + view)
        if family.startswith("fresh"):
            spec["seed"]=EDIT_SEED
        return dict(spec,size=STD if family.endswith("16") else SIZE)
    if name.startswith(("trim48_", "slim48_", "slim16_")):
        family, view = name.split("_")
        # All of Orla remains visible. The direct panel's white padding was
        # repeated by the edit model, including its dotted vertical boundary.
        spec = design(("clean48_" if family=="trim48" else "arc48_") + view)
        name=take(HERE/"active48"/"image.png","athlete.png",
                  crop=(352,0,5280,8448),size=(1120,1920))
        return dict(spec,guides=[name],size=STD if family.endswith("16") else SIZE)
    if name.startswith(("arc16_", "arc48_", "dial16_", "dial48_")):
        family, view = name.split("_")
        spec = design("spin48_" + view)
        return dict(spec, sampler="euler" if family.startswith("arc") else "lcm",
                    size=STD if family.endswith("16") else SIZE, prompt=turntable(view))
    if name.startswith(("clean48_", "light48_", "plain48_")):
        # Isolate resampling from the camera instruction and anchor. The
        # earlier texture pass repeated a speckled pattern behind the subject.
        family, view = name.split("_")
        spec = design("spin48_" + view)
        return dict(spec, sampler={"clean48":"euler", "light48":"lcm", "plain48":"spectral"}[family])
    if name.startswith(("turn16_", "turn48_", "base16_", "base48_", "spin16_", "spin48_")):
        # A single common Orla anchor for the entire sweep. No chained edits.
        family,view=name.split("_")
        base="active16" if family.startswith("turn") else "active48"
        size=SIZE if family.endswith("48") else STD
        yaw,pitch=VIEWS[view]
        if view not in DIRECTIONS:
            raise ValueError("The original front is the anchor")
        guide=HERE/base/"image.png"
        origin=json.loads((guide.parent/"receipt.json").read_bytes())
        if (origin["variant"]!=base or origin["study"].get("source")!="direct" or
                origin["inputs"]!={"direct4_front.png":"1735c43d069b8d31cdcdb57beda92c7f3f300f7a9b1e5b00636879ff72baa7b4"}
                or digest(guide)!=origin["sha256"]):
            raise ValueError("Check stationary subject and anchor")
        filename=base+".png"
        if (INPUT/filename).exists():
            if digest(INPUT/filename)!=origin["sha256"]:
                raise ValueError("Refusing to replace an anchor")
        else:
            shutil.copyfile(guide,INPUT/filename)
        tilt=(f"{abs(pitch)} degrees {'above' if pitch>0 else 'below'} horizontal, aimed at the waist"
              if pitch else "level at waist height")
        change=f"Move only the camera {abs(yaw)} degrees around her, {tilt}."
        prompt=(
            "The 26 year old athlete in <Picture 1> is <Subject 1>. The target image is a single full-length "
            "photograph of <Subject 1> taken simultaneously by a second camera during the same 3D scan. "
            +DIRECTIONS[view]+" "+change+" "
            "Her pose is frozen. Keep the same head, neck, shoulders, hips, feet and hands aligned in that pose. "
            "Straight arms angle away from the torso 22 degrees from vertical. The fingers are relaxed and slightly "
            "separated, pointing down. Open palms face in the same direction as her chest. The subject does not "
            "turn to look at the camera. Preserve her exact identity and proportions, the same strong shoulders, "
            "full projecting bust, narrow athletic waist, rounded hips, powerful thighs and calves. Same facial "
            "features, green eyes and expression. Fully bald, completely bare brow ridges, bare pink lid margins "
            "without lash hair. No eyebrow hair or stubble. Preserve her freckles and natural skin variation. "
            "The exact same flat opaque cobalt pigment remains on her skin throughout. Two separate round patches "
            "fully cover the chest and a low tapered patch covers the entire pelvis and extends under to a fully "
            "covered rounded seat. Clear outer hips and back above the seat. The blue has zero thickness with "
            "smooth uninterrupted shading across its edges. No seams, ridges or straps. "
            "One subject, same magnification, long lens, crown to soles, all fingertips inside the frame. "+FLAT)
        if family.startswith("spin"):
            direction=DIRECTIONS[view]
            if view in ("left","right"):
                direction+=(" The lens is exactly perpendicular to her side. The two heels align at one point "
                            "and her two feet appear as just one. Only the near arm and near hand are visible. "
                            "The far hand is completely hidden behind her thigh.")
            prompt=(
                "The woman in <Picture 1> is <Subject 1>. Show <Subject 1> in one new photograph. "
                +direction+" "+change+" "
                "She is the same adult athlete frozen in precisely the same low A pose. Keep the same face and "
                "expression, entirely hairless head, bare brows and lashless eyelids. Keep her exact curves and "
                "muscle tone, straight arms angled out, open palms facing the same way as her chest, feet parallel. "
                "Keep the opaque blue markings exactly flush on the surface, fully covering chest, pelvis and seat, "
                "with clear outer hips. Only the colour changes. The same even diffuse illumination from all sides, "
                "matte skin, neutral daylight and smooth plain white cyclorama. Unretouched photograph from a "
                "distant telephoto camera. Show the entire figure from crown to toes with clear space all around. "
                "No lettering.")
        return dict(prompt=prompt,guides=[filename],sampler="texture",size=size,view=view,
                    angle=[yaw,pitch],source="direct")
    if name in ("active16","active48"):
        guide=HERE/"direct4_front"/"image.png"
        origin=json.loads((guide.parent/"receipt.json").read_bytes())
        if (origin["origin"]["pixels"]!="f34dfa4bd84bb7de402520e800e4892d3b483b096960ef5757aa7e29644330f5"
                or digest(guide)!=origin["sha256"]):
            raise ValueError("Restore the selected direct front")
        filename=take(guide,"direct4_front.png")
        prompt=(
            "The adult woman in <Picture 1> is <Subject 1>. The target image is a single unretouched full-body "
            "photograph of this same 26 year old athlete during a cross-polarised 3D scan, seen straight on. "
            "Make her completely hairless, including her face. Both brow ridges show only continuous, softly freckled "
            "bare skin from temple to nose. No eyebrow hair or dark brow pigment at all. Both upper and lower eyelids "
            "have bare, fine pink rims without eyelashes or liner. Preserve the natural lids and crease over the green "
            "eyes. Smooth bald scalp and bare ears. Keep her exact facial proportions, nose, jaw, smile and expression. "
            "Give her a more athletic and curvier physique while preserving her height and face. Rounded deltoids with "
            "visible separation at the upper arms, a narrower ribcage tapering into a distinctly defined waist, a flat "
            "athletic abdomen with soft oblique lines and subtle muscle definition. Keep her very full naturally "
            "projecting bust. Full high rounded hips and powerful sculpted thighs taper towards the knees, firm calves. "
            "Keep the exact opaque cobalt-blue pigment shapes from <Picture 1> covering her chest, pelvis and seat. "
            "Clear outer hips. The colour lies flat, with uninterrupted surface shading at its boundary. "
            "Both straight arms now angle out 22 degrees away from her sides with open hands clear of her hips. "
            "Palms point at the camera, finger tips down slightly separated, thumbs out. Neutral stance and parallel bare "
            "feet hip width apart. Waist-height long lens, frame from crown to toes with a small clear margin all around. "
            "Clinical daylight colour photograph with the even exposure of a polarised light tent. White fill above, "
            "below and all around the lens and subject, equal light on both sides, matte diffuse skin, no glare, hot spots "
            "or cast shadows. Preserve actual pores, small freckles of uneven size and colour, natural creases around "
            "knuckles and joints, subtle capillaries. No makeup, smoothing, added sharpness or film grain. "
            "All in focus on seamless uniform pale grey. No writing.")
        return dict(prompt=prompt,guides=[filename],sampler="texture",size=SIZE if name=="active48" else STD,
                    view="front",angle=[0,0],source="direct")
    if name in ("orbit4","tilts2"):
        guide=HERE/"direct4"/"image.png"
        if digest(guide)!="f34dfa4bd84bb7de402520e800e4892d3b483b096960ef5757aa7e29644330f5":
            raise ValueError("Restore the selected direct sheet before expanding the orbit")
        filename=take(guide,"direct4_small.png",size=(3584,1536))
        if name=="orbit4":
            layout=["left135","right135","right","right45"]
            shot=(
                "The target image is the four missing views in this 3D modelling turnaround. "
                "Make ONE wide horizontal row of FOUR equally spaced, uncropped, head-to-toe photographs. "
                "All cameras are level at waist height. These are four new camera positions. Left to right, "
                "first a BACK three-quarter view, 135 degrees, facing away and towards image LEFT, see her back and one ear. "
                "Second a BACK three-quarter view from the other side, facing away and towards image RIGHT, see her back "
                "and the other ear. Third a true side profile facing RIGHT, her nose points horizontally to the RIGHT edge, "
                "one eye is visible. Fourth a FRONT three-quarter view facing towards us and to image RIGHT, both eyes visible. "
                "The first two frames show the back of her head and her heels. The last two show her nose pointing right. ")
            size=(7168,3072)
        else:
            layout=["high","low"]
            shot=(
                "The target image is a two-view full body photographic reference for 3D reconstruction. Exactly TWO "
                "equally wide panels side by side. Left panel, the camera is high ABOVE her, looking DOWN 35 degrees "
                "in the front three-quarter view, her nose points towards image LEFT and towards us. Show the top of "
                "the scalp, shoulders, nose, toes and floor. She looks at the horizon, not up at the lens. "
                "Right panel, the other camera photographs her through a clear glass platform from low BELOW her, looking "
                "UP 35 degrees in rear three-quarter view, facing AWAY and towards image RIGHT. See the undersides of both "
                "feet, the back of her head and her back. No floor line or reflection. No part of her face visible in this panel. ")
            size=(4096,3072)
        prompt=(
            "The same adult woman in all four photographs of <Picture 1> is <Subject 1>. "+shot+
            "The camera moves around <Subject 1> and her pose stays exactly as in the photographs. Head and feet face "
            "the same direction as her torso. Her arms hang relaxed with a narrow gap to the thighs and fingers down. "
            "Copy her fit and curvy proportions, naturally projecting full bust, defined waist, rounded hips, strong thighs "
            "and calves exactly from <Picture 1>. Keep her very same face, slight smile, fine freckles, bald scalp, bare ears "
            "and feet. Keep the opaque blue markings from <Picture 1>, two round chest patches and a tapered front pelvic "
            "patch continuing below to full seat coverage. Unbroken clear skin on both outer hips, shoulders and back above "
            "the waist. Pigment only, flush, no bands, straps, pressure or seams. Preserve the same natural diffuse colour, "
            "flat and even cross-polarised studio light, without glare, rim light or cast shadows. Long lens, constant scale, "
            "whole figure in focus, seamless pale neutral background without text. Clear margins around the crown and feet.")
        return dict(prompt=prompt,guides=[filename],sampler="texture",size=size,view="sheet",
                    layout=layout,source="direct")
    if name=="direct4":
        prompt=(
            "The adult woman shown four times in <Picture 1> is <Subject 1>. The portrait in <Picture 2> is <Subject 2>. "
            "The target image is a precise photographic full body turnaround for a 3D character modelling studio. "
            "Keep the composition of <Picture 1>, one horizontal row of FOUR equally spaced full-length views of the SAME "
            "26 year old woman on an even white cyclorama. Left to right, exactly front, front three-quarter facing "
            "45 degrees towards image left, exact 90 degree profile facing image left, exact rear with both heels visible. "
            "Only the camera moves. Fixed waist-height long lens, constant scale, equal crown height and common ground line. "
            "Preserve the distinctive fit and curvy athletic silhouette in <Picture 1>. She has strong rounded shoulders, "
            "subtle deltoid and arm definition, a very full naturally projecting bust with the same forward reach visible in "
            "the side view of <Picture 1>, a defined narrow waist, a flat gently toned abdomen, rounded hips, strong full "
            "thighs tapering to the knees and defined calves. Balanced erect posture with a relaxed lower back. "
            "Take her facial identity, green eyes, individual copper freckles, fair warm skin and slight closed mouth smile "
            "from <Subject 2>. Use the exact same face, expression and build in every panel. Completely bald smooth scalp, "
            "bare ears and feet, hairless body. Replace the green tank and shorts with flat opaque cobalt colour markings. "
            "Two separate round opaque patches give full chest coverage. One compact opaque tapered pelvic marking "
            "continues underneath to a rounded fully covered seat. The outer hips and back above the waist are clear. "
            "Only the pigment changes across the edges. No straps, seams, folds, tightening or lift. "
            "She holds the same low A pose in all four views. Feet hip width apart, knees straight, arms straight and about "
            "22 degrees from vertical, relaxed separated fingers pointing down, palms facing forward with the chest. "
            "Head, shoulders, hips, toes and gaze face together. Precisely one unmoving pose. "
            "Unretouched, evenly exposed diffuse colour photography. Large cross-polarised sources surrounding the subject, "
            "equal frontal fill on both sides, matte skin, fine natural variation, no highlights, shadows or reflections. "
            "No writing. Show all four figures from the top of the head to the soles including all fingertips, clear margins.")
        return dict(prompt=prompt,guides=["signed.png","portrait.png"],sampler="texture",
                    size=(7168,3072),view="sheet",layout=["front","left45","left","rear"],source="signed")
    if name in ("cast16","blank16","pale16"):
        prompt = (
            "The grey mannequin in <Picture 1> is <Subject 1>. The adult woman in <Picture 2> is <Subject 2>. "
            "The target image is a single head-to-toe reference photograph of <Subject 2>, aged 26, for a 3D figure modelling studio. "
            "Only the framing, exact outline below the chin, pose and position of opaque blue colour come from <Subject 1>. "
            "Match its standing proportions, shoulder line, waist, forward projection, hip width and the spacing of her fingers and toes. "
            "Her head is level and she looks directly at the camera. Her expression, eyelids, jaw, eyebrows, green eyes, "
            "cheek colour and fine scattered freckles come from <Subject 2>. She has a completely bald scalp and bare ears. "
            "She is fully covered at the chest, pelvis and seat by opaque matte ultramarine pigment transfers in exactly the blue regions "
            "of <Subject 1>. At their boundaries only the colour changes. The natural curves continue undisturbed through the blue. "
            "A colour-calibrated scan photograph with broad, even illumination from a symmetrical array of cross-polarised sources "
            "all around the lens and subject, including below the lens. Matte skin reflects the same soft light on both sides, "
            "with no hotspots or cast shadows. Preserve fine facial lines, faint capillaries and the variation in pigment on the arms "
            "and legs in the unretouched file. The entire figure is in focus on seamless uniform pale grey. No lettering.")
        style={"cast16":"form","blank16":"blank","pale16":"pale"}[name]
        return dict(prompt=prompt,guides=[f"front_{style}.png","portrait.png"],sampler="texture",
                    size=STD,view="front",angle=[0,0],source="form")
    if name in FRONTS:
        sampler, size = FRONTS[name]
        files = ["body.png", "portrait.png"]
        if name.startswith(("tight", "ink")):
            files[0] = take(INPUT / "body.png", "shoulders_down.png", (0, 270, 765, 1312))
            files[1] = take(INPUT / "portrait.png", "face_crop.png", (100, 102, 940, 1026))
        prompt = INK if name == "ink16" else PHOTO
        if name.startswith(("tight", "ink", "flat")):
            prompt = prompt.split("Soft overcast")[0] + FLAT
        return dict(prompt=prompt, guides=files, size=size, sampler=sampler,
                    lora=0, view="front")
    method, anchor, view = name.split("_")
    files = [from_result(anchor, method)]
    if method == "sheet":
        prompt = ("The woman in <Picture 1> is <Subject 1>. The target image is a contact sheet of four equally wide "
                  "full-length photographs of <Subject 1> in a single row. From left to right the views are straight front, "
                  "exact left-facing profile, straight back and exact right-facing profile. All photographs have identical "
                  "scale, floor line, camera height and expression. Each shows one full person and the same stationary pose. " + KEEP)
        return dict(prompt=prompt.replace(KEEP, KEEP.split("The background")[0]+FLAT), guides=files,
                    size=(6656, 3072), sampler="texture", view="sheet")
    yaw, pitch = VIEWS[view]
    az = "left" if yaw > 0 else "right"
    tilt = f"{abs(pitch)} degrees {'above' if pitch>0 else 'below'} horizontal" if pitch else "level at waist height"
    change = f"Orbit the camera {abs(yaw)} degrees so she faces image {az}, {tilt}."
    if view == "rear":
        change = "Orbit the camera 180 degrees at waist height."
    if method in ("guided","crop","compact"):
        style={"blank16":"blank","pale16":"pale"}.get(anchor,"form")
        files.insert(0,f"{view}_{style}.png")
        binding = ("The grey mannequin in <Picture 1> is <Subject 1>. The adult woman in <Picture 2> is <Subject 2>. "
                   "The target image is a single head-to-toe reference photograph of <Subject 2> in the precise "
                   "framing, viewpoint and pose of <Subject 1>. Its outline, silhouette of the nose, placement of the "
                   "hands, feet and all opaque blue pigment areas determine where these appear in the photograph. "
                   "All complexion, identity, facial features, skin colour and fine markings come from <Subject 2>. ")
    elif method == "block":
        path = INPUT / (view + "_block.png")
        guide(view, path)
        files.insert(0, path.name)
        binding = ("The viewpoint and pose of the grey figure in <Picture 1> are <Subject 1>. "
                   "The woman in <Picture 2> is <Subject 2>. The target image is a single full-length photograph of "
                   "<Subject 2> seen from the camera of <Subject 1>. Match the projected nose, arms, hand positions and feet "
                   "of <Subject 1>. Replace the grey dummy completely with the woman, keeping her own proportions and skin. ")
    elif method == "words":
        binding = ("The woman in <Picture 1> is <Subject 1>. The target image is a single full-length photograph "
                   "of <Subject 1> from a new camera. ")
    else:
        raise ValueError(name)
    result=dict(prompt=binding + change + " " + DIRECTIONS[view] + " " + KEEP.split("The background")[0] +
                "Keep her entire figure in focus, crown through soles with clear margins on all sides. " + FLAT,
                guides=files, size=STD, sampler="texture", view=view, angle=[yaw, pitch])
    if method in ("guided","crop","compact"):
        result["source"]="form"
    return result


def previews(name):
    dest = HERE / name
    with Image.open(dest / "image.png") as im:
        w, h = im.size
        face = im.crop((w//2-h//10, 0, w//2+h//10, h//5))
        face.thumbnail((940, 940), Image.Resampling.LANCZOS)
        face.save(dest / "face.png")
        im.thumbnail((1600 if w>h else 800, 1200), Image.Resampling.LANCZOS)
        im.save(dest / "preview.png")


def main(names):
    import fcntl
    lock = open("gpu.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from comfy_script import runtime
    runtime.load(SERVER, watch=False, save_script_source=False)
    from comfy_script.runtime.node import nodes
    for name in names:
        if (HERE / name / "submitted").exists():
            raise FileExistsError(name)
        spec = design(name)
        print(name, spec["size"], spec["sampler"], spec["guides"], flush=True)
        data = graph(name, nodes, spec)
        render(name, data, spec)
        previews(name)
        if name.startswith("block_") or spec.get("source")=="form":
            shutil.copyfile(INPUT / spec["guides"][0], HERE / name / "guide.png")
        if name.startswith("shot_") and name+"_rays.png" in spec["guides"]:
            file, = [g for g in spec["guides"] if g==name+"_rays.png"]
            shutil.copyfile(INPUT / file, HERE / name / "guide.png")
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
