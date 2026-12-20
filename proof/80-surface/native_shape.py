"""Audit the reloaded neutral surface in the untouched camera grids.

Reference colour, depth and normals are from a single approved sheet. A
working grid score is never a substitute for this independent native pass.
"""
from pathlib import Path
from time import monotonic
from hashlib import sha256
import numpy as np
from run_pair import CACHE,read,save,unpack
from banana import sha
from third import lens
from publish_review import attach
from publish_step import WEB
from depth.rays import digest
from depth.inspection import pair,projected_spans,angle
from depth.coverage import gaps
from depth.evaluate import summarize,relief
from inspect_pair import render,CODES


LIMITS=Path(__file__).resolve().parents[1]/'78-depth'/'tolerances.json'


def measure(z,d,valid,ok,span,px,*,limits=LIMITS,draw=None):
    sealed=read(limits)['limits']
    delta=np.where(valid&ok,d-z,np.nan).astype('f')
    bands={}
    for title,limit in sealed.items():
        s=limit['sigmaSpan']*span*px
        e=relief(delta,valid,s) if s else delta
        tol=span*limit['toleranceSpan']
        bands[title]=summarize(e,valid,tol)
        if draw:draw(title,e,valid,tol)
    return bands


def report(s,card,key,*,full=True,draw=None,glb=None):
    if (card['sheet']!=s.raw['inputs']['sheet'] or
        not card.get('trianglesOnly') or not card.get('joined')):
        raise ValueError('Expected joined triangle geometry tied to this capture')
    q,t,n=unpack(card)
    h=sha256()
    for x in (q,t,n):h.update(memoryview(np.ascontiguousarray(x)))
    if h.hexdigest()[:16]!=card['key']:
        raise ValueError('Geometry changed')
    f=lens(card['cameras']['front'])
    if glb is not None:
        from clay.neutral_export import read as read_glb
        if sha(glb)!=card['neutralGlb']['sha256']:
            raise ValueError('Changed neutral export')
        xyz,faces,_=read_glb(glb)
        if not np.array_equal(t,faces) or np.max(np.abs(f.unproject(q)-xyz))>s.fixture.span*1.e-5:
            raise ValueError('GLB and viewer differ')
        q=np.float32(f.project(xyz))
        t=faces
    c=lens(card['cameras'][key])
    path=s.native/(key+'.npz')
    source=sha(path)
    if source!=s.raw['views'][key]['pack']:
        raise ValueError('Changed native reference')
    with np.load(path,allow_pickle=False) as rec:
        dom=rec['domain']
        vd=rec['valid']
        vn=rec['normalValid']
        target=(rec['normal'].astype('f')-127.5)/CODES
    with np.load(CACHE/s.name/(key+'-decoded.npz'),allow_pickle=False) as rec:
        if source!=rec['pack']:
            raise ValueError('Range is from a different reference')
        z=rec['raw']
    # The viewer's reference PNG stays byte-identical. Transform its
    # display endpoints by the same global affine as the measured samples.
    raw_limits=np.percentile(z[dom&vd],[.1,99.9]).tolist()
    scaling=card.get('range',{}).get(key)
    if scaling:
        from bearing import calibrated
        z=calibrated(z, scaling)
    exterior=card.get('exteriorOnly',False)
    hit,d,_,actual=render(c,f,s.shape(key),q,t,n,geom=True,exterior_only=exterior)
    del _
    ok=hit>=0
    pos=c.project(f.unproject(q)).astype('f')
    width=projected_spans(pos,t,hit) if full else None
    from depth.section import outward
    samples=gaps(pos,t[outward(pos,t)] if exterior else t,dom) if full else None
    # Joined assets supply no artist-authored normals. Measure the same
    # triangle-derived field on both paths through the inspector.
    stats=pair(z,d,target,actual,actual,dom,ok,vd,vn,c.scale*s.fixture.span,
               full=full,subpixels=samples,extent=width)
    if full:
        from depth.shell.deviation import diagnose
        detail,focus=diagnose(z,d,target,actual,dom,ok,vd,vn,s.fixture.span,c.scale)
        stats.update(detail)
        stats['focus'].update(focus)
        from depth.shell.quiet import inspect as quiet_regions
        stats["quiet"],stats["focus"]["quiet"]=quiet_regions(
            target,actual,dom&vn,ok,c.scale*s.fixture.span)
    if card.get("baseDisk"):
        boundary=card["baseDisk"]["triangles"]
        inferred=hit>=boundary
        inside=dom&inferred
        observed=dom&ok&~inferred
        stats["baseDisk"]=dict(visible=int(inferred.sum()),inside=int(inside.sum()),
             outside=int((~dom&inferred).sum()),fitted=int(observed.sum()),
             fittedCoverage=float(observed.sum()/dom.sum()),
             depth=summarize(np.where(ok&~inferred,d-z,np.nan),vd&dom,
                             read(LIMITS)['limits']['depth']['toleranceSpan']*s.fixture.span))
    stats['displayRangeMm']=raw_limits
    stats['calibratedRangeMm']=np.percentile(z[dom&vd],[.1,99.9]).tolist()
    stats['agreement']=measure(z,d,vd&dom,ok,s.fixture.span,c.scale,draw=draw)
    stats['angle10']=summarize(np.where(ok,angle(actual,target),np.nan),vn&dom,10.)
    data=dict(neutralGlb=card.get('neutralGlb') if glb is not None else None,depthCalibration=scaling,exteriorOnly=exterior,view=key,camera=c.record(),portrait=f.record(),source=source,export=card['key'],
              limits=sha(LIMITS),rays=stats,depthDomain=digest(vd&dom),normalDomain=digest(vn&dom))
    return data


def inspect(s,tag,keys=None,*,full=True,resume=True,live=False):
    from neutral_shape import display
    dest=CACHE/tag/'sculpt'
    card=read(dest/'card.json')
    views=read(WEB/'views.json')
    for k,rec in card['cameras'].items():
        for axis in ['R','offset','center','scale','inverse_distance','aspect']:
            views[k].pop(axis,None)
        views[k].update(rec)
    from make_heads import fingerprint,HERE,ROOT
    # Invalidate cached ray reports when a measurement kernel changes.
    revision=fingerprint([HERE/(name+'.py') for name in
         ('inspect_pair','native_shape','publish_review','third','run_pair','bearing')]+[
         p for p in (ROOT/'pipeline/depth').rglob('*')
         if p.suffix in ('.py','.cc','.cpp','.h','.hpp')])
    for k in keys or list(card['cameras']):
        start=monotonic()
        path=dest/('native-'+k+'.json')
        data=read(path) if resume and path.exists() else None
        if data and data.get('comparison')==revision and (not full or 'widths' in data['rays']):
            if (data['limits']!=sha(LIMITS) or data['export']!=card['key'] or
                data.get('source')!=s.raw['views'][k]['pack'] or data.get('view')!=k or
                data.get('camera')!=card['cameras'][k] or
                data.get('portrait')!=card['cameras']['front'] or
                data.get('neutralGlb')!=card.get('neutralGlb') or
                data.get('depthCalibration')!=card.get('range',{}).get(k) or
                data.get('exteriorOnly',False)!=card.get('exteriorOnly',False)):
                raise ValueError('Stale native check')
        else:
            glb=dest/'head.glb' if card.get('neutralGlb') else None
            data=report(s,card,k,full=full,glb=glb)
            data['comparison']=revision
            if full:save(path,data)
        stats=data['rays']
        attach(s,views,card,data)
        card['inspections'][k]['agreement']=stats['agreement']
        print('Native',card['key'],k,round(monotonic()-start,1),round(stats['coverage']*100,3),
              *[round(stats[field][q],2) for field in ('depth','surface') for q in ('median','p95')],
              *[round(row['within']*100,2) for row in stats['agreement'].values()],flush=True)
        if full:
            save(dest/'card.json',card)
            if live:
                doc=read(WEB/'work-steps.json')
                if len(doc['steps'])==1 and doc['steps'][0]['key']==card['key']:
                    display(s,card)
    return card
