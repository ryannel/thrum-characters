"""M0-B facial study. Internally mm in Blender axes, origin between the eyes.
The Blender scene and contract interchange are always metres.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
import math
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "workspace/m0-anatomy"
LIBRARY = ROOT / ".cache/sculpt98/library"
sys.path.insert(0, str(ROOT))
from thrum_pipeline.contract import assert_not_holdout

ACTORS = ("ivar", "mara")
TAKES = ("Smile to AA", "OO to seal", "FF contact", "Down, blink, reopen", "Let me out")
CHANNELS = "jaw smileL smileR aa oo seal ff blink down tongue curl".split()
INPUTS = {
    ".cache/diff94/ivar/take.blend": "e53f8f10dd0cd05bbbb0c7be71f467f61f56b6dd2d710f32ba9c2ad7517f1dbb",
    ".cache/diff94/mara/take.blend": "e4c09a56f8b09e3c11c8bceb2ad0ea7b9a00056b8794ff44270d468ccca3bebb",
    ".cache/lids96/ivar/correction.npz": "be5973e5cffc35952835b0d0aa4ffc7ac05243809d1c3d0922f4a488587ca5d1",
    ".cache/lids96/mara/correction.npz": "2bece1d704b692c45d06bf060e3811b979e2aea11beffa840cbc8834aedc13f7",
    ".cache/sculpt98/library/human-base.blend": "3c121505651140ceb4d69fd1d8923f7788ffadd81672f5be14845a5f2c75c137",
}

def pinned(path):
    with (ROOT / path).open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != INPUTS[path]:
            raise ValueError(f'Unpinned input {path}')
    return ROOT / path

def dev(actor):
    assert_not_holdout(actor)
    if actor not in ACTORS:
        raise ValueError('This trial uses two development heads only')
    return actor

def neutral(**kw):
    if set(kw).difference(CHANNELS):
        raise KeyError(kw.keys())
    return {k:float(kw.get(k, 0)) for k in CHANNELS}

def ramp(t):
    x = min(1., max(0., t))
    return x*x*(3-2*x)

def controls(actor, transition, t):
    """Playback score with separate jaw, tissue and gaze. No jaw baked into a viseme.
    A silent mouthed line tests /l/, /m/ and tongue release between the vowels.
    Contrasting acting choices, fixed for the same person across all foundations.
    """
    is_ivar = dev(actor) == "ivar"
    if not 0 <= t <= 1:
        raise ValueError(t)
    left,right = (.68,.35) if is_ivar else (.44,.79)
    strength = .94 if is_ivar else 1.
    # Peak blink lands exactly on the requested midpoint for both.
    if transition == 4:
        b = ramp((t-(.22 if is_ivar else .26))/.21)*ramp((.88-t)/(.34 if is_ivar else .32))
        return neutral(blink=b, down=1-ramp((t-.35)/.48))
    t = t + (.045 if is_ivar else -.04)*math.sin(2*math.pi*t)
    smile = neutral(smileL=left, smileR=right, jaw=.115)
    aa = neutral(aa=1, jaw=strength)
    oo = neutral(oo=1, jaw=.32)
    seal = neutral(seal=1)
    if transition == 1:
        keys = [(0,smile), (1,aa)]
    elif transition == 2:
        keys = [(0,oo), (1,seal)]
    elif transition == 3:
        keys = [(0,neutral(jaw=.30,aa=.28)), (.88,neutral(jaw=.13,ff=1)), (1,neutral(jaw=.13,ff=1))]
    elif transition == 5:
        keys = [(0,neutral(jaw=.50, tongue=.97, curl=1)),
                (.13,neutral(jaw=.64, aa=.58, tongue=.55, curl=.25)),
                (.24,neutral(jaw=.24,tongue=.7,curl=.64)),
                (.34,seal),
                (.46,neutral(jaw=.28,smileL=left*.59,smileR=right*.59)),
                (.60,neutral(jaw=strength*.92,aa=.8,tongue=.63)),
                (.72,oo),(.82,neutral(jaw=.33,tongue=.9,curl=.83)),
                (1,neutral())]
    else:
        raise ValueError(transition)
    for (a,start),(b,end) in zip(keys, keys[1:]):
        if t <= b:
            u = ramp((t-a)/(b-a))
            return {k:(1-u)*start[k]+u*end[k] for k in CHANNELS}
    return keys[-1][1].copy()

def pitch(angle):
    s,c = math.sin(angle),math.cos(angle)
    return np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])

def jaw(c, pivot):
    """Single rigid TMJ transform. Glide builds nonlinearly as the jaw opens."""
    x = c['jaw']
    if not 0 <= x <= 1:
        raise ValueError('Jaw excursion outside study envelope')
    R = pitch(math.radians(15)*x)
    slide = np.array([0.,-3.8,-1.35]) * x*x
    return R, np.asarray(pivot) - np.asarray(pivot) @ R.T + slide

def jaw_space(pos, weights, transform, inverse=False):
    """Invert the actual head/jaw LBS affine map before storing corrective keys."""
    R, trans = transform
    w = np.asarray(weights).reshape(-1,1)
    if not inverse:
        return pos + w*(pos@(R-np.eye(3)).T + trans)
    q = pos - w*trans
    # In the YZ plane this is a scaled complex rotation.
    a,b = 1.+w[:,0]*(R[1,1]-1), w[:,0]*R[2,1]
    d = a*a + b*b
    return np.stack((q[:,0],(a*q[:,1]+b*q[:,2])/d,(a*q[:,2]-b*q[:,1])/d),axis=1)

@lru_cache(maxsize=2)
def target(actor):
    path = OUT / f'inputs/{dev(actor)}.npz'
    with np.load(path,allow_pickle=False) as data:
        return dict(vertices=data['Body'],triangles=data['Body_tri'],
                    landmarks={k[5:]:data[k] for k in data if k.startswith('mark_')})

@lru_cache(maxsize=1)
def eye_mesh():
    with np.load(OUT / 'inputs/globe.npz',allow_pickle=False) as data:
        return data['v'], data['tri'], data['uv']

def gaze(c):
    return pitch(math.radians(21)*c['down'])

def with_eyes(model, c):
    pos = dict(model.pose(c))
    v,tri,_ = eye_mesh()
    for name,p in model.eyes.items():
        pos[name] = v @ gaze(c).T + p
    return pos

def mesh_parts(model):
    v,tri,_ = eye_mesh()
    return {**model.rest, **{k:(v+p,tri) for k,p in model.eyes.items()}}

