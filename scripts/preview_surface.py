"""Evaluate the shared colour correction on an existing, private viewer copy.

Keep the frozen input and published assets intact. Recalculate from the
frozen maps on each invocation, never stack a correction on its own output.
This is an inspection aid, not a way to publish or validate an export.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'pipeline'))
from raster import read
from surface_light import balance, registered, level, ear_mask, confidence, orientation
from exported import parse


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(file, content):
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as tmp:
        tmp.write(content)
    Path(tmp.name).replace(file)


def encode(image):
    data = io.BytesIO()
    image.save(data, format='PNG', compress_level=2)
    return data.getvalue()


def read_normal(path):
    """Read only the embedded skin normal, leaving the GLB and its hash intact."""
    import struct
    with path.open('rb') as f:
        magic, version, _, size, kind = struct.unpack('<4sIII4s', f.read(20))
        if (magic, version, kind) != (b'glTF', 2, b'JSON'):
            raise ValueError('Expected a GLB 2.0 head')
        doc = json.loads(f.read(size))
        face = next(m for m in doc['meshes'] if m['name']=='Face')
        mat = doc['materials'][face['primitives'][0]['material']]
        texture = doc['textures'][mat['normalTexture']['index']]
        img = doc['images'][texture['source']]
        view = doc['bufferViews'][img['bufferView']]
        f.seek(28 + size + view.get('byteOffset', 0))
        data = f.read(view['byteLength'])
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image.convert('RGB'), dtype='f')/127.5 - 1.


def replay_boundary(scan, colour, normal, baseline, views, matches):
    """Approximate the earlier skin blend from the frozen exposure layers.

    Only reverse it where the delivered pixel still looks like that blend.
    A later measured camera or an independently fitted macro wins. A real
    build applies the visibility mask before any of these later steps.
    """
    from skin import angular, values
    from surface_light import ear_support
    from base import ramp, unit
    if digest(scan/'projection.jpg') != digest(views) or digest(scan.parent/'maps/skin.jpg') != digest(baseline):
        raise ValueError('Scan does not match the saved colour. Use the corresponding inputs.')
    cfg = read(scan/'confidence.png').astype('f')/255.
    with Image.open(scan/'boundary.png') as image:
        band = np.asarray(image).astype('f')
    alpha = band[:, :, 3]/255.
    weight = ear_mask(ear_support(cfg), matches)*alpha
    use = weight > .001
    if not use.any():
        return 0
    tone, _, gain = values(scan)
    projected = angular(scan, '', cfg, tone.astype('f'), gain)[use]
    posterior = band[use, :3]
    prediction = projected + alpha[use, None]*(posterior-projected)
    matches = ramp(30., 8., np.abs(prediction-colour[use]).max(1))
    w = (weight[use]*matches)[:, None]
    colour[use] += w*(projected-posterior)
    slope = read(scan/'normal.jpg')[use, :2].astype('f')/127.5 - 1.
    normal[use, :2] += w*slope*(.21+.75*ramp(.002, .58, cfg[use, 1:2]))
    normal[use] = unit(normal[use])
    return int(np.count_nonzero(w > .5))


def preview(source, target, names, inputs=None):
    source, target = source.resolve(), target.resolve()
    if (source == target or not target.is_relative_to(ROOT/'.cache') or
            'Working preview' not in (target/'index.html').read_text()):
        raise ValueError('Use a separate Working preview below .cache')
    dst, src = target/'public/characters', source/'public/characters'
    pending = {}
    catalog = dst/'catalog.json'
    actors = json.loads(catalog.read_bytes())
    for name in names:
        if not name.isascii() or not name.replace('-', '').replace('_', '').isalnum():
            raise ValueError('Invalid subject')
        row = next(item for item in actors if item['id'] == name)
        folder, dest = src/name, dst/name
        if not dest.resolve().is_relative_to(target) or not (dest/'surfaces').resolve().is_relative_to(target):
            raise ValueError('Preview must be self-contained')
        meta = json.loads((folder/'asset.json').read_bytes())
        current = json.loads((dest/'asset.json').read_bytes())
        if 'surfaceStudy' in meta:
            raise ValueError('Select a frozen baseline')
        for f, h in meta['resources'].items():
            if digest(folder/f) != h:
                raise ValueError('Changed input '+f)
            if digest(dest/f) != h:
                raise ValueError('Different input in preview '+f)
        if current.get('surfaceStudy', {}).get('baseline', current['resources']['surfaces/combined.jpg']) != meta['resources']['surfaces/combined.jpg']:
            raise ValueError('Preview does not match the baseline')
        base, views, tripo = [folder/'surfaces'/(k+'.jpg') for k in ('combined','views','tripo')]
        colour = read(base).astype('f')
        normal = read_normal(folder/'lod0.glb')
        if normal.shape != colour.shape:
            raise ValueError('Expected matching master normal and colour')
        ear = None
        angular, native = read(views), read(tripo)
        matches = registered(level(angular),level(native))
        if inputs:
            ear = replay_boundary(inputs/name/'scan', colour, normal, base, views, matches)
        trust = confidence(inputs/name/'scan') if inputs else None
        _, (v, tri, _, uv) = next(parse(folder/'lod0.glb', ('Face',), uv=True))
        field = orientation(v, uv, tri)
        result = balance(colour, angular, native, normal, matches, trust, field)
        result['visibleEarTexels'] = ear
        name_n = 'surfaces/study-normal.png'
        pending[dest/name_n] = encode(Image.fromarray(np.uint8(np.clip(np.rint((normal+1.)*127.5), 0, 255))))
        meta['resources'][name_n] = hashlib.sha256(pending[dest/name_n]).hexdigest()
        result['normal'] = name_n
        result.update(baseline=digest(base), views=digest(views), tripo=digest(tripo))
        image = Image.fromarray(np.uint8(np.clip(np.rint(colour),0,255)))
        lips = meta.get('lipAtlas')
        if lips and lips.get('layout') == [4,2]:
            from perioral_light import balance_atlas
            file = 'surfaces/study-labial.png'
            with Image.open(folder/lips['albedo']) as rgba:
                lip = np.array(rgba.convert('RGBA'))
            result['lipPeakEV'] = balance_atlas(lip, np.asarray(image), lips['rect'])
            pending[dest/file] = encode(Image.fromarray(lip))
            meta['resources'][file] = hashlib.sha256(pending[dest/file]).hexdigest()
            result['labial'] = file
        for lod, dim in meta['sizes'].items():
            path = 'surfaces/study-colour'+('' if lod=='0' else '-lod'+lod)+'.png'
            data = encode(image if image.size==(dim,dim) else image.resize((dim,dim),Image.Resampling.LANCZOS))
            pending[dest/path] = data
            meta['resources'][path] = hashlib.sha256(data).hexdigest()
        meta['surfaceStudy'] = result
        data = json.dumps(meta, indent=2).encode()
        pending[dest/'asset.json'] = data
        revision = hashlib.sha256(data).hexdigest()
        if 'hair' in row:
            hair = dest/'hair/manifest.json'
            if json.loads(hair.read_bytes())['heads'] != [meta['resources'][f'lod{k}.glb'] for k in range(3)]:
                raise ValueError('Groom belongs to a different head')
            revision += '.' + digest(hair)
        row.update(revision=revision, preview='Material study')
        print(name, json.dumps(result), flush=True)
    for path, data in pending.items():
        replace(path, data)
    replace(catalog, json.dumps(actors, ensure_ascii=False, indent=2).encode())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('names', nargs='+')
    p.add_argument('--source', required=True, type=Path, help='Frozen web folder')
    p.add_argument('--target', required=True, type=Path, help='Private Working preview web folder')
    p.add_argument('--inputs', type=Path, help='Matching sources/ folder to replay the ear blend')
    args = p.parse_args()
    preview(args.source, args.target, args.names, args.inputs)
