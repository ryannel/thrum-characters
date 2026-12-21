"""Private pod worker. Each named intervention has an immutable job directory."""
import sys
import shutil
import json
from PIL import Image
from h3 import HERE, SERVER, SIZE, graph, render, digest
from h3_block import VIEWS, guide

STD = (3328, 4992)
INPUT = HERE / "ComfyUI/input"
PHOTO = (HERE / "h3-photo.txt").read_text().strip()
FRONTS = {
    "photo48": ("lcm", SIZE), "photo16": ("lcm", STD), "texture16": ("texture", STD),
    "spectral16": ("spectral", STD), "euler16": ("euler", STD),
    "tight16": ("texture", STD), "faith16": ("texture", STD), "tight48": ("texture", SIZE),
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


def from_result(name):
    src = HERE / name / "image.png"
    if digest(src) != json.loads((src.parent / "receipt.json").read_bytes())["sha256"]:
        raise ValueError("Wrong front")
    return take(src, name + "_guide.png", size=(2048, 3072))


def design(name):
    if name in FRONTS:
        sampler, size = FRONTS[name]
        files = ["body.png", "portrait.png"]
        if name.startswith(("tight", "faith")):
            files[0] = take(INPUT / "body.png", "shoulders_down.png", (0, 248, 765, 1312))
            files[1] = take(INPUT / "portrait.png", "face_crop.png", (100, 102, 940, 1026))
        return dict(prompt=PHOTO, guides=files, size=size, sampler=sampler,
                    lora=1.0 if name == "faith16" else 0, view="front")
    method, anchor, view = name.split("_")
    files = [from_result(anchor)]
    if method == "sheet":
        prompt = ("The woman in <Picture 1> is <Subject 1>. The target image is a contact sheet of four equally wide "
                  "full-length photographs of <Subject 1> in a single row. From left to right the views are straight front, "
                  "exact left-facing profile, straight back and exact right-facing profile. All photographs have identical "
                  "scale, floor line, camera height and expression. Each shows one full person and the same stationary pose. " + KEEP)
        return dict(prompt=prompt, guides=files, size=(6656, 3072), sampler="texture", view="sheet")
    yaw, pitch = VIEWS[view]
    az = "left" if yaw > 0 else "right"
    tilt = f"{abs(pitch)} degrees {'above' if pitch>0 else 'below'} horizontal" if pitch else "level at waist height"
    change = f"Orbit the camera {abs(yaw)} degrees so she faces image {az}, {tilt}."
    if view == "rear":
        change = "Orbit the camera 180 degrees at waist height."
    if method == "block":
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
    return dict(prompt=binding + change + " " + DIRECTIONS[view] + " " + KEEP,
                guides=files, size=STD, sampler="texture", view=view, angle=[yaw, pitch])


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
        if name.startswith("block_"):
            shutil.copyfile(INPUT / spec["guides"][0], HERE / name / "guide.png")
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
