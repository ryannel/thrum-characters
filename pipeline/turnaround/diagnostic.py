"""Private, source-centred diagnostics for one checked export.

Use the same native first hits that went into score.json. Print previews are
downsampled after the numerical comparison. They never enter a fit or a score.
"""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from banana import sha
from base import normals, unit
from clay.observations import DENSE
from raster import interp, raster
from .capture import plate, read, save

BG = (20, 30, 36)
PAPER = (236, 235, 222)
MINT = (126, 221, 199)
NEAR = (239, 96, 63)
FAR = (64, 144, 224)
HOLE = (227, 71, 166)
UNAVAILABLE = (255, 195, 86)
BANDS = ('depth', 'local', 'fine')
SIGN = 'positive = exported surface closer to camera'


def archive(path, view, domain, hits, rendered, fields):
    """Preserve off-silhouette renders. Missing support must never encode zero."""
    if (domain.dtype != bool or domain.shape != view.z.shape or np.any(view.valid & ~domain)
            or hits.shape != domain.shape or rendered.shape != domain.shape
            or any(fields[k].shape != domain.shape for k in BANDS)):
        raise ValueError('Different source grid or domain')
    expected = view.valid & (hits >= 0)
    if not np.array_equal(np.isfinite(fields['depth']), expected):
        raise ValueError('Invalid error support')
    camera = view.camera
    np.savez(path,
             renderedMm=np.where(hits >= 0, rendered, np.nan).astype('f'),
             sourceMm=np.where(view.valid, view.z, np.nan).astype('f'),
             signedMm=fields['depth'], localMm=fields['local'], fineMm=fields['fine'],
             domain=domain, R=camera.R, scale=camera.scale, offset=camera.offset, sign=SIGN)
    return dict(file=path.name, sha256=sha(path))


def deviation(error, domain, valid, tolerance):
    """Colour an error *before* resizing, with constant saturation at three limits."""
    img = np.full((*domain.shape, 3), BG, 'uint8')
    img[domain & ~valid] = UNAVAILABLE
    img[valid & ~np.isfinite(error)] = HOLE
    for positive, colour in ((True, NEAR), (False, FAR)):
        mask = valid & np.isfinite(error) & ((error >= 0) == positive)
        weight = np.minimum(np.abs(error[mask]) / (3. * tolerance), 1.)[:, None]
        img[mask] = (1 - weight) * PAPER + weight * colour
    return img


def depth(z, good, bounds):
    low, high = bounds
    img = np.full((*good.shape, 3), BG, 'uint8')
    values = np.clip((z[good]-low) / max(high-low, np.finfo('f').eps), 0., 1.)
    img[good] = (31 + 220*values[:, None])
    return img


def clay(camera, size, geometry):
    """A second, uniform, antialiased render for display only."""
    vertices, triangles = geometry
    cam = camera.resample(2.)
    w, h = size
    hit, bar, _ = raster(cam.project(vertices), triangles, 2*w, 2*h)
    valid = hit >= 0
    n = unit(interp(normals(vertices, triangles), triangles, hit[valid], bar[valid])) @ cam.R.T
    key = np.maximum(0., n @ [-.61, .57, .55])
    fill = np.maximum(0., n @ [.62, .32, .72])
    rim = np.maximum(0., n @ [.82, .18, -.54])
    light = .29 + .48*key + .24*fill + .23*rim
    img = np.full((*hit.shape, 3), BG, 'uint8')
    img[valid] = np.clip(light[:, None] * [250, 235, 215] + [4, 6, 8], 0, 255)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def caption(draw, x, y, text, size, colour=PAPER):
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        font = ImageFont.load_default(size=size)
    draw.text((x, y), text, fill=colour, font=font)


def preview(path, view, colour, geometry, domain, hits, rendered, fields, result):
    """Identical framing across all columns. Keep boundaries where they occurred."""
    h, w = domain.shape
    scale = min(390/w, 490/h)
    size = int(round(w*scale)), int(round(h*scale))
    box = (size[0]+10, size[1]+42)
    image = Image.new('RGB', (4*box[0]+30, 2*box[1]+95), BG)
    draw = ImageDraw.Draw(image)
    caption(draw, 20, 15, f'THRUM    /    {view.name}    /    EXPORTED CLAY', 20, MINT)
    caption(draw, 20, 45, f"Native grid   {w} x {h}     Hit   {result['depth']['coverage']:.2%}"
            f"     Source missing   {int((domain & ~view.valid).sum()):,}", 16)
    bounds = np.percentile(view.z[view.valid], [.5, 99.5])
    def put(i, title, array):
        x, y = 20 + i%4*box[0], 82 + i//4*box[1]
        caption(draw, x, y, title, 17)
        if array.shape[:2] != size[::-1]:
            array = cv2.resize(array, size, interpolation=cv2.INTER_AREA)
        image.paste(Image.fromarray(array), (x, y+28))
    if colour.size != (w, h):
        raise ValueError('Mismatched colour crop')
    put(0, 'Reference', np.asarray(colour.convert('RGB')))
    put(1, 'Neutral clay', clay(view.camera.resample(scale), size, geometry))
    put(2, 'Source depth', depth(view.z, view.valid, bounds))
    put(3, 'Rendered depth', depth(rendered, hits >= 0, bounds))
    for i, key in enumerate(BANDS, 4):
        r = result[key]
        put(i, f"{key.title()}   {r['within']:.1%} within {r['tolerance']:.3f} mm",
            deviation(fields[key], domain, view.valid, r['tolerance']))
    x, y = 20 + 3*box[0], 82 + box[1]
    caption(draw, x, y, 'Signed error', 18, MINT)
    for i, (text, ink) in enumerate((('Closer', NEAR), ('Farther', FAR),
                                      ('Lost sample or neighbourhood', HOLE),
                                      ('No source depth', UNAVAILABLE))):
        top = y+36+i*30
        draw.rectangle((x, top, x+18, top+18), fill=ink)
        caption(draw, x+30, top, text, 15)
    for i, text in enumerate(('White marks zero error.', 'Colour saturates at 3x the limit.',
                              'Both depth maps share one scale.', 'Nearer surfaces are brighter.')):
        caption(draw, x, y+180+i*24, text, 15)
    image.save(path, quality=94, subsampling=0)
    return dict(file=path.name, sha256=sha(path), depthDisplayMm=bounds.tolist())


class Evidence:
    """Context-managed to release the large colour atlas even after a failed fit."""
    def __init__(self, directory, atlas, portrait, reg):
        self.directory = Path(directory)
        self.portrait = portrait
        source = plate(atlas)
        review = atlas/'review.json'
        info = read(review)
        if (reg.get('outlineOnly') or (atlas/'geometry-only.json').exists()
                or info.get('blocked') or sha(review) != reg['review']
                or sha(source) != reg['inputs']['sheet'] or info['sha256'] != sha(source)
                or sha(portrait) != reg['inputs']['front']
                or any(c['heads'] != 1 or c['light']['flags'] for c in info['cells'])):
            raise ValueError('Expected an approved, unchanged colour source')
        self.boxes = {k: c['crop'] for k, c in zip(DENSE, info['cells'], strict=True)}
        self.separate = 'atlasFront' in reg['views']
        self.source = source
        self.entries = {}

    def __enter__(self):
        self.directory.mkdir(exist_ok=True, parents=True)
        self.image = Image.open(self.source)
        return self

    def __exit__(self, *_):
        self.image.close()

    def add(self, view, geometry, domain, hits, rendered, fields, result):
        key = view.name
        crop = (Image.open(self.portrait) if key == 'front' and self.separate
                else self.image.crop(self.boxes['front' if key == 'atlasFront' else key]))
        with crop:
            self.entries[key] = dict(
                numeric=archive(self.directory/(key+'.npz'), view, domain, hits, rendered, fields),
                preview=preview(self.directory/(key+'.jpg'), view, crop, geometry, domain, hits,
                                rendered, fields, result))

    def seal(self, scores):
        if self.entries.keys() != scores['views'].keys():
            raise ValueError('Incomplete exported evidence')
        record = {k: scores[k] for k in ('glb', 'calibration', 'evidence', 'limits', 'acceptance')}
        save(self.directory/'index.json', dict(record, sign=SIGN, views=self.entries, published=False))
