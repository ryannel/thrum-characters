"""Audit possible colour sources on a fixed, reloaded surface, without baking colour."""
import cv2
import numpy as np

from h3_colour import pigment
from h3_publish import INDEX, bank, h3
from h3_surfaces import HOME, record, joint_camera
from depth.camera import Camera
from raster import raster
from sculpt.surface import Surface

# Use the same geometry throughout. Never count the held views as fit data.
FOUR = ("Front", "Left", "Rear", "Right")
SIX = FOUR + ("L 135", "R 135")
LEVEL = SIX + ("L 45", "R 45")
TEN = LEVEL + ("High", "Low")
SETS = {"four": FOUR, "six": SIX, "level": LEVEL, "ten": TEN}
PALETTE = np.array([[82, 86, 100], [238, 166, 59], [44, 197, 158], [59, 116, 218],
                    [221, 88, 153]], dtype="uint8")


def geometry(mesh):
    vertices = mesh.xyz[mesh.faces]
    centres = vertices.mean(1)
    sides = vertices[:, 1:] - vertices[:, :1]
    normal = np.cross(sides[:, 0], sides[:, 1])
    area = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(1e-12, area[:, None])
    if not np.isfinite(centres).all() or not np.isfinite(area).all() or area.sum() <= 0:
        raise ValueError("Invalid reloaded geometry")
    return centres, normal, area / area.sum()


def candidate(frame, mesh, centres, normal, root):
    """Sample each triangle once. Test facing, occlusion and distance to rejected pixels."""
    def source(key, mode):
        path = root / frame["images"][key]
        if h3.digest(path) != path.stem:
            raise ValueError("Changed source " + key)
        return cv2.imread(str(path), mode)

    rgb = source("source", cv2.IMREAD_COLOR)[:, :, ::-1]
    mask = source("mask", cv2.IMREAD_GRAYSCALE) > 0
    h, w = mask.shape
    if tuple(frame["shape"]) != mask.shape or rgb.shape[:2] != mask.shape:
        raise ValueError("Camera and source disagree")
    camera = Camera(**frame["camera"])
    hit, _, depth = raster(camera.project(mesh.xyz), mesh.faces, w, h)
    p = camera.project(centres)
    x, y = np.rint(p[:, :2]).astype(int).T
    in_frame = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    # A two-pixel depth allowance for snapping steep triangles to a pixel centre.
    seen = (in_frame & (normal @ camera.R[2] > .45) & (hit[y, x] >= 0)
            & (np.abs(depth[y, x] - p[:, 2]) * camera.scale <= 2.0) & mask[y, x])
    ink = pigment(rgb)
    a = rgb.astype("int16")
    warm = (a[:, :, 0] - a[:, :, 2] > 18) & (a[:, :, 0] - a[:, :, 1] > 4)
    clean = warm & ~ink & mask
    safe = cv2.distanceTransform(clean.astype("uint8"), cv2.DIST_L2, 5)[y, x]
    body_height = 1 + np.ptp(np.where(mask)[0])
    return dict(hit=hit, seen=seen, ink=seen & ink[y, x], clean=seen & clean[y, x],
                margin=np.where(seen, safe / body_height, 0.))


def count(views, names, radius):
    return sum((views[k]["clean"] & (views[k]["margin"] > radius)).astype("int16") for k in names)


def agreement(requested, alternative):
    """Keep candidates only where both projections pass. Either can veto a pigment edge."""
    return dict(ink=requested["ink"]|alternative["ink"],
                clean=requested["clean"]&alternative["clean"],
                margin=np.minimum(requested["margin"],alternative["margin"]))


def measure(views, names, area, radius=.01):
    counts = count(views, names, radius)
    any_ink = np.logical_or.reduce([views[k]["ink"] for k in names])
    shade = np.minimum(counts, 2)
    shade[(counts == 0) & any_ink] = 3
    shade[(counts > 0) & any_ink] = 4
    def fraction(condition, group=None):
        if group is None:
            return round(float(area[condition].sum()), 5)
        if not area[group].sum():
            return None
        return round(float(area[condition & group].sum() / area[group].sum()), 5)
    behind = views["Rear"]["ink"]
    return dict(eligible=fraction(counts > 0), repeated=fraction(counts >= 2),
                unmarked=fraction((counts > 0) & ~any_ink),
                conflict=fraction(shade == 4), blocked=fraction(shade == 3),
                rear=fraction(counts > 0, behind), rearRepeat=fraction(counts >= 2, behind)), shade


def table(views, area):
    stats = {}
    shades = {}
    for key, names in SETS.items():
        stats[key], shades[key] = measure(views, names, area)
        stats[key]["optimistic"] = measure(views, names, area, 0.)[0]["eligible"]
    total = stats["ten"]["eligible"]
    # One omitted observation, with the same mesh and every other observation held fixed.
    gain = {k: round(total - measure(views, [v for v in TEN if v != k], area)[0]["eligible"], 5)
            for k in TEN}
    return stats, shades, gain


def publish():
    index = bank.read(INDEX)
    review = HOME / "review"
    role = "h3-sources"
    catalog = bank.read(bank.REVIEW / "catalog.json")["orla"]
    base = index["published"]["review_final"]
    if catalog["h3-review_final"]["key"] != base:
        raise ValueError("Restore the pinned ten-camera surface comparison")
    data = record(bank.REVIEW, base)
    key = data["frames"]["Front"]["result"]["builds"]["volume"]
    model = record(review, key)
    path = review / model["glb"]
    if path.stem != h3.digest(path):
        raise ValueError("Wrong sculpt")
    mesh, _ = Surface.reload(path)
    centres, normal, area = geometry(mesh)
    views, stable = {}, {}
    for frame in model["frames"]:
        name = frame["name"]
        source = data["frames"][name]
        if (frame["job"] != source["job"] or source["result"]["builds"]["volume"] != key
                or name in views):
            raise ValueError("Mismatched surface or source")
        views[name] = candidate(frame, mesh, centres, normal, review)
        if frame["used"]:
            stable[name]=views[name]
        else:
            camera=joint_camera(source,frame["shape"])
            check=candidate(dict(frame,camera=camera.record()),mesh,centres,normal,review)
            stable[name]=agreement(views[name],check)
    if set(views) != set(TEN):
        raise ValueError("Must include all ten observations")
    stats, shades, gain = table(views, area)
    stats["stable"], shades["stable"]=measure(stable,TEN,area)
    stats["stable"]["optimistic"]=measure(stable,TEN,area,0.)[0]["eligible"]
    cache = bank.Cache(bank.BANK, False)
    for name, result in views.items():
        hit = result["hit"]
        frame = data["frames"][name]
        for group, shade in shades.items():
            rgb = PALETTE[shade[hit]]
            rgb[hit < 0] = 18
            frame["images"]["skin" + group.title()] = bank.image(cache, rgb)
        frame["sources"] = dict(added=gain[name], build=key)
    data.update(role=role, h3Study="Orla · Where is the colour supported?",
                sourceArea=stats, uniqueArea=gain,
                finding="Area on one fixed, reloaded surface. A colour candidate needs a clear view away from edges. Pink flags a conflict with pigment elsewhere. Camera mismatch can create false candidates.")
    ident = cache.blob(bank.encode(data), "json").split(".")[0]
    with bank.updating(bank.REVIEW / "catalog.json") as catalog:
        catalog["orla"][role] = dict(title="H3 · " + data["h3Study"], key=ident,
                                     views=list(data["views"]), kind="body")
    print(stats)
    print(gain)
    print("sources", ident)


if __name__ == "__main__":
    publish()
