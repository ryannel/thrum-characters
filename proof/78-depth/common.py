"""Private study paths. Do not write to the source plates or the public viewer."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT/'.cache/depth78'
BASE = HERE.parent/'75-photo-fit'
sys.path.insert(0,str(ROOT/'pipeline'))
from banana import sha


def read(path):
    return json.loads(path.read_text())


def save(path,data):
    def convert(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(type(obj))
    path.parent.mkdir(parents=True,exist_ok=True)
    # A concurrent review must see the previous complete record or the next
    # one. Keep the serialized bytes and file permissions stable on update.
    body = json.dumps(data, indent=2, allow_nan=False, default=convert) + '\n'
    tmp = None
    try:
        with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                prefix='.' + path.name + '-', delete=False) as out:
            tmp = Path(out.name)
            out.write(body)
        if path.exists():
            tmp.chmod(path.stat().st_mode & 0o777)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def saved(name):
    """Check original observations and restore a missing fit cache offline."""
    from clay.observations import pack
    src = ROOT/'sources'/name
    old = BASE/name
    source = read(old/'source.json')
    atlas,fields = [ROOT/source[k] for k in ('atlas','fields')]
    recipe = read(old/'registration.json')
    raw = {'landmarks':src/'front.points.json','recipe':src/'recipe.json','front':src/'front.png',
           'sheet':atlas/'sheet.jpg','normal':fields/'normal.png','depth':fields/'depth.png'}
    if ({k:sha(p) for k,p in raw.items()} != recipe['inputs']
            or recipe['inputs']['sheet'] != source['sheet']
            or any(sha(src/(k+'.png'))!=v for k,v in recipe['portrait']['inputs'].items())):
        raise ValueError('Different study inputs')
    review = read(atlas/'review.json')
    if (review['sha256']!=source['sheet'] or
            read(atlas/'sheet.json')['inputs']!={'front.png':sha(src/'front.png')} or
            any(read(fields/(k+'.json'))['inputs']!={'sheet.jpg':source['sheet']} for k in ('normal','depth'))):
        raise ValueError('Invalid source chain')
    blocked = any(c['light']['flags'] for c in review['cells'])
    if blocked != recipe['outlineOnly']:
        raise ValueError('Colour gate changed')
    if blocked:
        lock = read(atlas/'geometry-only.json')
        if (lock['sheet']!=source['sheet'] or lock['colourAllowed'] is not False
                or lock['review']!=sha(atlas/'review.json') or lock['angles']!=sha(atlas/'angles.json')):
            raise ValueError('Missing geometry-only authorisation')
    path = ROOT/'.cache/photo75'/name/'input'
    if not (path/'source.json').exists():
        path = CACHE/name/'input'
        if not (path/'source.json').exists():
            pack(src,path,atlas,fields,portrait=True,outline_only=blocked)
    meta = read(path/'source.json')
    if (any(meta[k]!=recipe[k] for k in ('inputs','fit','portrait','outlineOnly','jawConfidence'))
            or meta['test']!=recipe['check'] or meta['review']!=sha(atlas/'review.json')
            or meta['recipe']!=read(src/'recipe.json')):
        raise ValueError('Different packed observation. Inspect landmarks and prepare again.')
    if sha(old/'clay.glb')!=read(old/'study.json')['clay']:
        raise ValueError('Changed private baseline')
    return path,atlas,fields
