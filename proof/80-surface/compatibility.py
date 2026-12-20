"""What can be agreed before any shape is proposed? Never edit the masks."""
import numpy as np
from run_pair import CACHE,save,read
from shape_check import plates
from depth.visual_hull import Bounds,Outline
from depth.evaluate import patches


def certify(s,name='optic1',directory=CACHE):
    es=plates(s,name)
    limits=read(__import__('pathlib').Path(__file__).resolve().parents[1]/'78-depth'/'tolerances.json')['limits']
    tol=s.fixture.span*limits['depth']['toleranceSpan']
    outlines=[Outline.from_mask(e.name,e.camera,e.domain) for e in es]
    results={}
    for e,src in zip(es,outlines,strict=True):
        peers=[o for o in outlines if o.name!=src.name]
        b=Bounds.collect(peers,pixels=1.)
        w=b.witness(src,e.domain)
        impossible=e.domain & ~b.feasible(src)
        flexible=e.domain & ~b.feasible(src,extra=tol)
        generous=e.domain & ~b.feasible(src,extra=2.*tol)
        with np.load(CACHE/s.name/(e.name+'-decoded.npz')) as d:
            change=(e.z-d['raw'])[e.valid]
        row=dict(witness=w,pixels=int(e.domain.sum()),conflicts=int(impossible.sum()),
                 largest=patches(impossible),withTolerance=int(flexible.sum()),
                 twiceTolerance=int(generous.sum()),conditioningDelta=np.percentile(change,[5,50,95]).tolist())
        results[e.name]=row
        print(e.name,round(w['required'],1),[a['view'] for a in w['constraints']],
              *[row[k] for k in ('conflicts','withTolerance','twiceTolerance')],
              np.round(row['conditioningDelta'],1).tolist(),flush=True)
    save(directory/(name+'-support.json'),dict(paddingPx=1.,toleranceMm=tol,
          sheet=s.raw['inputs']['sheet'],cameras={e.name:e.camera.record() for e in es},views=results))
    return results


def perspective(s,name,directory=CACHE,*,emit=True):
    """Fixed parallel/perspective lenses, no assumption of consistent range."""
    from depth.shell.compatible import Cones
    from depth.visual_hull import vertices
    from depth.registration import distance
    from pathlib import Path
    from banana import sha
    limits=Path(__file__).resolve().parents[1]/'78-depth'/'tolerances.json'
    tol=s.fixture.span*read(limits)['limits']['depth']['toleranceSpan']
    images=plates(s,name)
    result=dict(sheet=s.raw['inputs']['sheet'],calibration=sha(CACHE/(name+'-calibration.json')),
                toleranceMm=tol,paddingPx=1.,views={})
    for e in images:
        b=Cones.collect([a for a in images if a.name!=e.name])
        m=e.domain
        counts=[]
        for slack in (0.,tol,2.*tol):
            possible=b.feasible(e.camera,m.shape,slack)
            issue=m&~possible
            if slack==0:
                outside=distance(possible)
                y,x=np.unravel_index(np.argmin(np.where(m,outside,np.inf)),m.shape)
                witness=b.witness(e.camera,[x,y]) if issue.any() else None
                largest=patches(issue)
            counts.append(int(issue.sum()))
        row=dict(expected=int(m.sum()),impossible=counts[0],withTolerance=counts[1],
                 twiceTolerance=counts[2],witness=witness,patches=largest)
        result["views"][e.name]=row
        if emit:print(e.name,row['expected'],*counts,round(witness['requiredMm'],2) if witness else 0,
                        [p['peer'] for p in witness['walls']] if witness else [],flush=True)
    save(directory/(name+'-cones.json'),result)
    return result
