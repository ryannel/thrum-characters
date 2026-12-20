"""Final eye fitting and portable rig checks on a saved, sealed HM08 fit.

Keep the range solution intact. Rebuild the same skinned model from its
cage, solve insert support against the exterior, and check the new export
before exposing the result. No capture, re-registration or publication.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from banana import sha
from clay.fit import validate_motion, safety
from clay.rig import model, eyeballs, export
from clay.verify import Rig, rig_checks
from . import sockets


def storage(v):
    return (.001*v).astype('<f4').astype(float)*1000.


def check_parts(rig,parts):
    """Require the same saved vertices, topology and vertex order."""
    if {part.name for part in parts}!=set(rig.parts):
        raise ValueError('Different model parts')
    for part in parts:
        v,t = rig.parts[part.name]
        if (not np.array_equal(part.t,t) or
                not np.allclose(storage(part.v),v,rtol=0.,atol=1.e-6)):
            raise ValueError('The cage does not reproduce '+part.name)


def inputs(source,cal):
    cage = source.with_name('cage.npz')
    sheet = cal/'cameras.json'
    fixed = cal/'scaffold.npz'
    reg = json.loads(sheet.read_text())
    parent = json.loads(source.with_name('report.json').read_text())
    if (sha(source)!=parent['sha256'] or sha(cage)!=parent['cageHash']
            or sha(sheet)!=parent['calibration'] or sha(fixed)!=reg['reference']
            or parent['inputs']!=reg['inputs'] or parent['published'] is not False):
        raise ValueError('Different source fit, landmarks or calibration')
    with np.load(fixed,allow_pickle=False) as data:
        p = data['p']
    with np.load(cage,allow_pickle=False) as data:
        body = data['body']
        eyes = list(zip(data['centres'],data['radii'],data['rings'],strict=True))
        if (len(eyes)!=2 or not np.isfinite(data['radii']).all() or
                np.min(data['radii'])<=0 or not np.isfinite(data['centres']).all()):
            raise ValueError('Invalid eye inserts')
        joints,parts = model(body)
        if not np.allclose(parts[0].v,data['subdivision'],rtol=0.,atol=1.e-9):
            raise ValueError('Different subdivision')
        parts[0].v = parts[0].v+data['offsets']
    return parent,reg['span'],p,body,joints,parts,eyes


def fit(source,cal,target):
    """Write a separate checked GLB, preserving neutral cage and metadata."""
    source,cal,target = map(Path,(source,cal,target))
    if target.parent.resolve()==source.parent.resolve():
        raise ValueError('Keep the original range fit')
    parent,span,p,body,joints,parts,eyes = inputs(source,cal)
    rig = Rig(source)
    check_parts(rig,[*parts,eyeballs(eyes,joints)])
    info = dict(inputs=parent['inputs'],calibration=parent['calibration'],native=parent['native'],
                parent=parent['sha256'],parentCage=parent['cageHash'],published=False)
    info['before'] = sockets.verify(rig,body,eyes,p,span,require=False)
    skin = parts[0]
    before = skin.v
    skin.v,eyes,info['fit'] = sockets.fit(body,before,skin.t,eyes,joints,p,span)
    info['safety'] = safety(before,skin.v,skin.t)
    if not info['safety']['ok']:
        raise ValueError('Invalid skin after insert fit')
    parts.append(eyeballs(eyes,joints))
    target.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        file = Path(temp)/target.name
        export(file,joints,parts)
        result = Rig(file)
        check_parts(result,parts)
        if rig.names!=result.names or any(not np.array_equal(rig.weights[k][j],w)
                for k,weights in result.weights.items() for j,w in weights.items()):
            raise ValueError('Rig changed after fitting eyelids')
        info['rig'] = rig_checks(file,True)
        validate_motion(info['rig'])
        info['after'] = sockets.verify(result,body,eyes,p,span)
        if any(o['n']==0 or o['satellitePx'] for o in info['after']['optical']):
            raise ValueError('The exported aperture is empty or disconnected')
        info['sha256'] = sha(file)
        v = result.parts['Skin'][0]
        delta = np.linalg.norm(v-rig.parts['Skin'][0],axis=1)
        info['skin'] = dict(changed=int(np.count_nonzero(delta)),maxMm=float(delta.max()),
                            storageMaxMm=float(np.linalg.norm(v-skin.v,axis=1).max()))
        with np.load(source.with_name('cage.npz'),allow_pickle=False) as saved:
            neutral = saved['subdivision']
        cage = file.with_name('cage.npz')
        np.savez(cage,body=body,centres=np.array([c for c,r,i in eyes]),
                 radii=np.array([r for c,r,i in eyes]),rings=np.array([i for c,r,i in eyes]),
                 subdivision=neutral,offsets=skin.v-neutral)
        info['cageHash'] = sha(cage)
        report = file.with_name('report.json')
        report.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
        for part in (cage,file,report):
            part.replace(target.parent/part.name)
    return info
