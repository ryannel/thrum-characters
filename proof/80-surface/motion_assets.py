"""Link a checked private actor to its own clean capture. Never publish to Studio."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

FILES = {"asset.json": "asset.json", "lod0.glb": "face.glb",
         "wrinkles.png": "wrinkles.png", "blink.png": "blink.png", "strain.png": "strain.png"}


def read(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=256)
def _digest(path, inode, modified, size):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(path):
    info = path.stat()
    return _digest(path, info.st_ino, info.st_mtime_ns, info.st_size)


def local(parent, name):
    """Refuse path components, symlinks and user-specified filenames."""
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',name):
        raise ValueError('Invalid build name')
    folder = parent/name
    if folder.resolve() != folder:
        raise ValueError('Unexpected build directory')
    return folder


def describe(web, sheet, tag, reviewed=False):
    base = local(web.parent, tag)
    actor = local(base, 'preview')
    meta = read(actor/'asset.json')
    report = read(base/'sculpt'/'report.json')
    paint = read(base/'actor'/'material.json')
    ref = read(web.parent/'input'/'source.json')
    native = read(web.parent/'native'/'registration.json')
    info = meta['research']
    if (ref.get('outlineOnly') or 'guide' in ref['inputs'] or ref['inputs']['sheet'] != sheet
            or info['published'] is not False or info['inputs'] != report['inputs']
            or info['sculpt'] != report['sha256'] or report['sha256'] != digest(base/'sculpt'/'clay.glb')
            or report['inputs'] != paint['inputs'] or paint['colour']['hashes'] != ref['inputs']
            or native['inputs'] != ref['inputs'] or report['calibration'] != native['calibration']
            or paint['colour']['fit'] != digest(base/'sculpt'/'report.json')
            or paint['assembly'] != digest(base/'actor'/'assembly.json')
            or info['geometry'] != digest(base/'actor'/'geometry.npz')
            or not paint['colour']['lightingValidated'] or not meta['clips']):
        raise ValueError('Rig, cameras, material and reference must belong to one clean build')
    shots = read(web/'views.json')
    if set(shots) != set(report['cameras']) or len(shots) != 10:
        raise ValueError('Expected all ten registered views')
    views = {}
    for key, shot in shots.items():
        w,h = native['views'][key]['size']
        if [shot['w'],shot['h']] != [w,h]:
            raise ValueError('Camera and live crop dimensions disagree')
        views[key] = dict(report['cameras'][key], w=w, h=h, title=shot['title'],
                          photo=key+'-photo.'+('png' if shot.get('lossless') else 'jpg'))
    receipt = dict(build=tag, title=meta['subject']['name'], sheet=sheet,
                   asset=digest(actor/'asset.json'), sculpt=info['sculpt'], views=views,
                   glb=meta['resources']['lod0.glb'],
                   clips=meta['clips'], reviewed=reviewed, coverage={
                       k:dict(direct=p['directFraction'],trusted=p['trustedFraction'],size=p['resolution'])
                       for k,p in paint['statistics'].items()})
    files(web,receipt)
    return receipt


def files(web, item):
    folder = local(local(web.parent,item['build']),'preview')
    paths = {k:folder/f for k,f in FILES.items()}
    manifest = paths['asset.json']
    if manifest.is_symlink() or digest(manifest) != item['asset']:
        raise ValueError('Different actor manifest')
    meta = read(manifest)
    if (meta['research']['inputs']['sheet'] != item['sheet'] or
            meta['research']['sculpt'] != item['sculpt'] or meta['research']['published'] is not False
            or meta['resources']['lod0.glb'] != item['glb']
            or set(meta['resources']) != set(paths)-{'asset.json'}):
        raise ValueError('Mismatched actor')
    for key, expected in meta['resources'].items():
        if paths[key].is_symlink() or digest(paths[key]) != expected:
            raise ValueError('Different actor file '+key)
    return paths


def attach(web,sheet,tag,reviewed=False):
    doc = describe(web,sheet,tag,reviewed)
    output = web/'motion.json'
    pending = output.with_suffix('.tmp')
    pending.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    pending.replace(output)
    return doc


def cast(people):
    for name,(web,sha) in people.items():
        if not name.endswith('~clean') or not (web/'motion.json').is_file():
            continue
        try:
            item = read(web/'motion.json')
            if item['sheet'] == sha:
                yield name, item, files(web,item)
        except (ValueError, KeyError, OSError, TypeError):
            # One stale copy must not take all other performers offline.
            continue
