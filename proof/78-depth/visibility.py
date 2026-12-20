"""Paired first-hit and independent-support experiments on frozen sources.

Keep the sealed balance driver and the initial checked geometry. Substitute
only the two observation-level row builders within one offline process.
"""
from datetime import datetime,timezone
from dataclasses import replace
from unittest.mock import patch
from functools import partial
from pathlib import Path
import argparse
from common import HERE,ROOT,read,sha,np,save
from depth import steps,envelope,relative
from clay import score
from revisions import balance, original
from clay.verify import Rig
from native_peers import policy,source
from experiment import SOURCES
import paired_balance as study

SEAL = HERE/'visibility-design.json'


def design():
    records = {name:{k:sha(HERE/name/(k+'-peers.json')) for k in study.METHODS} for name in SOURCES}
    files = [Path(__file__),ROOT/'pipeline/depth/steps.py',ROOT/'pipeline/depth/peers.py',
             HERE/'native_peers.py',HERE/'paired_balance.py']
    return dict(base=sha(study.SEAL),peers=records,
                program={str(p.relative_to(ROOT)):sha(original(p)) for p in files},
                comparison='Orla saved boundary only, all four cohorts with independent weights',
                scope='Secondary analysis on previously measured people. Pilot on Orla saved.')


def seal(create=False):
    study.seal()
    current = design()
    if create and not SEAL.exists():
        save(SEAL,dict(utc=datetime.now(timezone.utc).isoformat(),design=current))
    if read(SEAL)['design']!=current:
        raise ValueError('Different visibility experiment')


def packed_factor(path,view,ref):
    if sha(path)!=ref['file']:
        raise ValueError('Different support colours')
    with np.load(path,allow_pickle=False) as rec:
        m = steps.relative_weight(rec['yes'],rec['no'])
    h,w = view.valid.shape
    if abs(m.shape[0]-4*h)>2 or abs(m.shape[1]-4*w)>2:
        raise ValueError('Different native observations')
    data = np.ones((4*h,4*w))
    data[:m.shape[0],:m.shape[1]] = m[:4*h,:4*w]
    return data.reshape(h,4,w,4).mean(axis=(1,3))


def fit(folder,cal,native,original,dest,limits,*,name,kind,weighted):
    geometry = Rig(original)
    eyes = geometry.parts['Eyes']
    span = read(cal/'cameras.json')['span']
    width = limits['depth']['toleranceSpan']*span
    bands = score.band_spec(limits,span)
    reach = max(b[1] for b in bands)
    ref = read(HERE/name/(kind+'-peers.json'))
    assert ref['settings']==policy(name,kind)
    assert ref['settings']['native']==sha(native/'registration.json')
    factors = {}
    original_rows = envelope.rows
    original_observation = relative.observation

    def apply(view):
        if not weighted:
            return view,1.
        key = view.name
        if key not in factors:
            file = source(name,kind)/(key+'.npz')
            factors[key] = packed_factor(file,view,ref['views'][key])
        return steps.reweight(view,factors[key])

    def observation(vertices,faces,normals,planes,view,precision,occluder=None):
        v,factor = apply(view)
        return original_observation(vertices,faces,normals,planes,v,
                                    replace(precision,slopes=precision.slopes*factor),occluder)

    def constraints(view,vertices,faces,maps,area,confidence,**params):
        yield from original_rows(view,vertices,faces,maps,area,confidence,**params)
        yield from steps.rows(apply(view)[0],vertices,faces,maps,tolerance=width,reach=reach,
                              occluder=eyes,channel_weight=len(bands))

    with patch.object(envelope,'rows',constraints),patch.object(relative,'observation',observation):
        result = balance.fit(folder,cal,native,original,dest,limits)
    if weighted:
        assert set(factors)==set(result['used'])
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seal',action='store_true')
    parser.add_argument('--boundary',action='store_true')
    parser.add_argument('tasks',nargs='*')
    args = parser.parse_args()
    seal(args.seal)
    for job in args.tasks:
        if args.boundary and job!='orla/saved':
            parser.error('Boundary-only pilot covers the development case')
        n,k = job.split('/')
        method = partial(fit,name=n,kind=k,weighted=not args.boundary)
        study.run(n,k,directory='boundary' if args.boundary else 'visibility',model=method,policy=design)
