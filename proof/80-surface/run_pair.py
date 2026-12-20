"""Front and left oblique from one reviewed sheet, one method for every subject."""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(1,str(Path(__file__).resolve().parents[1]/'78-depth'))

import numpy as np
from scipy.spatial.transform import Rotation
from align import FIT,tracks
from checkpoint import check,publish
from front import CACHE,inputs,read,save
from inspect_pair import review
from locked import unpack
from oblique import prepare_cell
from scan import load,directory
from turnaround.fields import measurement
from depth import merge as core
from depth.lenses import initial,rotation,from_features,global_fit,fit_support
from depth.optics import features,calibrate
from depth.turn import complete

clock=time.monotonic()
def now(stage):
    global clock
    print(stage,round(time.monotonic()-clock,2),flush=True)
    clock=time.monotonic()


def prepare(s):
    for k in ('front','left45'):
        load(s,k,build=True)
        prepare_cell(s,k)


def decoded(s,key):
    with np.load(directory(s)/(key+'-decoded.npz'),allow_pickle=False) as rec:
        if rec['pack']!=s.raw['views'][key]['pack']:raise ValueError('Different source pack')
        return {k:rec[k] for k in ('raw','mask','z')}


class Pair(core.SensorPair):
    """Adapt head tracks and the lossless first stamp to the generic ray solver."""

    def __init__(self,name):
        s=self.s=inputs(name)
        if s.target!='single' or s.old or s.close:
            raise ValueError('Require a single reviewed sheet')
        self.key='left45'
        stamp=read(CACHE/'corrected-card.json')
        if stamp['sheet']!=s.raw['inputs']['sheet']:raise ValueError('Stamp belongs to another sheet')
        fields=[measurement(s.native,k,s.raw,normals=True) for k in ('front',self.key)]
        masks=[s.domain(k)[0] for k in ('front',self.key)]
        def codes(k):
            with np.load(s.native/(k+'.npz'),allow_pickle=False) as raw:
                return (raw['normal'].astype('f')-127.5)/core.CODES
        super().__init__(s.fixture.span,*unpack(stamp),*fields,*masks,
                         codes('front'),codes(self.key),decoded(s,self.key))
        self.a,self.b,self.c,self.note=tracks(s,self.key,support=True)
        self.ids=np.ravel(list(FIT.values()))
        self.constraints=tracks(s,self.key)[3]

    def show(self,tag,solution):
        review(self.s,self.c,solution,tag,first=self.f,geo=True,details=False)


def frame(p,model='paired'):
    data=read(CACHE/(model+'.json'))
    if data.get('sheet',p.s.raw['inputs']['sheet'])!=p.s.raw['inputs']['sheet']:
        raise ValueError('Camera for another sheet')
    return p.set_cameras(data)


def seed(p):
    first=decoded(p.s,'front')
    d=complete(first['z'],first['mask'],p.grid)
    p.q=p.original.copy()
    p.q[:,2]=d[p.y,p.x]
    p.z=complete(p.incoming['z'],p.incoming['mask'],p.bgrid)


def lenses(p,prefix='',*,original=False):
    a,b,c,row=p.a,p.b,tracks(p.s,p.key)[2],p.constraints
    z=np.zeros_like(p.mask,'f')
    z[p.y,p.x]=p.original[:,2]
    m=features(p.f,c,z,p.normala,p.normalb,p.mask,p.domain,p.span)
    ix=p.ids.reshape(-1,2)
    _,p.model=calibrate(p.f,p.registered[1],a[ix],b[ix],row['gauge'],p.mask,p.domain,m,p.span,model='perspective-full')
    save(CACHE/(prefix+'features.json'),p.model)
    # Use the serialised values for an exact replay of either camera pass.
    p.model=read(CACHE/(prefix+'features.json'))
    base=p.f,p.c
    coarse=global_fit(p,from_features(p))
    save(CACHE/(prefix+'coarse.json'),coarse)
    p.set_cameras(coarse)
    seed(p)
    initial(p,density=8.)
    ori=Rotation.from_rotvec(rotation(p,p.z),degrees=True).as_matrix()
    p.f,p.c=base
    estimate=global_fit(p,ori,refined=True)
    if not original:estimate=fit_support(p,ori,estimate)
    estimate.update(sheet=p.s.raw['inputs']['sheet'])
    save(CACHE/(prefix+'paired.json'),estimate)
    p.set_cameras(estimate)


def range_pair(p,prefix='',condition=None):
    seed(p)
    initial(p,density=8.)
    np.save(CACHE/(prefix+'paired-seedA.npy'),p.q[:,2])
    z=core.guide(p)
    np.save(CACHE/(prefix+'guide-z.npy'),z)
    if condition:condition(p)
    return refine(p,z,prefix)


def refine(p,z,prefix):
    z=core.refine_range(p,z)
    np.save(CACHE/(prefix+'paired-z.npy'),z)
    return z


def normals(p):
    with (np.load(p.s.native/'front.npz') as first,
          np.load(p.s.native/(p.key+'.npz')) as second):
        core.extend_normals(p,first,second)


def front_pair(p,z,prefix=''):
    q,z=core.reciprocal(p,z)
    np.save(CACHE/(prefix+'matched-q.npy'),q)
    np.save(CACHE/(prefix+'matched-z.npy'),z)
    return core.edge(p,q,z),z


def merge(p,q,z,tag):
    q,mesh=core.project(p,q,z)
    np.save(CACHE/(tag+'-q.npy'),q)
    return mesh


def run(s,tag,*,live=False,original=False):
    if not tag.replace('-','').isalnum():raise ValueError('Invalid result name')
    p=Pair(s.name)
    prefix=tag+'-'
    lenses(p,prefix,original=original)
    now('lenses')
    z=range_pair(p,prefix)
    now('paired')
    p.q[:,2]=np.load(CACHE/(prefix+'paired-seedA.npy'))
    normals(p)
    if not original:
        from depth.mount import refine_mount, compare_crops
        # The first range solution supplies the overlap for estimating the rigid pose.
        # If it changes, re-run the range solve on the original sensor grids.
        file=CACHE/(prefix+'paired.json')
        prior=read(file)
        refined=refine_mount(p,prior,core.adjust(p,z))
        if refined is not prior:
            save(file,dict(refined,sheet=prior['sheet']))
            p.set_cameras(refined)
            z=range_pair(p,prefix)
            p.q[:,2]=np.load(CACHE/(prefix+'paired-seedA.npy'))
            now('calibrated range')
        # Locate corresponding normal patches on the calibrated rays. Keep
        # the previous camera unless withheld patches and the anchors agree.
        fixed=read(file)
        proposal=core.reconcile(p,core.adjust(p,z))
        alternative, comparison=compare_crops(p,fixed,proposal)
        if comparison is not None:
            save(CACHE/(prefix+'cut-check.json'),comparison)
        if alternative is not fixed:
            save(file,dict(alternative,sheet=prior['sheet'],earlyCut=True,original=fixed))
            frame(p,prefix+'paired')
            z=range_pair(p,prefix)
            p.q[:,2]=np.load(CACHE/(prefix+'paired-seedA.npy'))
            now('cropped range')
    q,z=front_pair(p,z,prefix)
    now('front')
    mesh=merge(p,q,z,tag)
    card=check(p.s,p.f,p.c,mesh,tag)
    print('Verified',card['key'])
    if live:publish(s,tag,progress='Two views merged',active=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--tag',default='paired-fit')
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--original',action='store_true',help='Reproduce the original soft camera fit')
    parser.add_argument('--live',action='store_true')
    args=parser.parse_args()
    s=inputs(args.name)
    if args.prepare or args.prepare_only:prepare(s)
    if not args.prepare_only:run(s,args.tag,original=args.original,live=args.live)

