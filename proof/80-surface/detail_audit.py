"""An inspection-only view of facial errors. Regions never influence the fit."""
import numpy as np
import cv2
from shape_check import from_viewer,read,CACHE,quantile,angle,normals
from depth.shell.match import raster_normals
from depth.shell.outline import constraints
from depth.shell.patches import matches
from depth.registration import distance


def regions(s,e,c,valid):
    span=s.fixture.span
    y,x=np.indices(valid.shape)
    yield 'all',valid
    if e.name=='front':
        # Sensor-aligned boxes derive solely from the detected image landmarks.
        p=np.load(s.cal/'scaffold.npz')['p']/span
        dx=(x-c.offset[0])/(c.scale*span)
        dy=(c.offset[1]-y)/(c.scale*span)
        spans=dict(face=([10,152,234,454],0.,0.),eyes=([33,263,159,386,145,374],.095,.092),
            bridge=([168,6,195,5],.17,.029),tip=([4,1,98,327,2],.062,.067),
            lips=([61,291,0,17],.07,.058),chin=([17,152],.44,.024),
            cheeks=([117,346,205,425],.06,.15),brow=([10,70,300],.06,.08))
        for name,(indices,ex,ey) in spans.items():
            (x0,y0),(x1,y1)=p[indices].min(0),p[indices].max(0)
            yield name,valid&(dx>=x0-ex)&(dx<=x1+ex)&(dy>=y0-ey)&(dy<=y1+ey)
    else:
        yy,xx=np.where(valid)
        # Report the middle half separately from the contour and base.
        mid=(y>=np.quantile(yy,.24)) & (y<=np.quantile(yy,.70))
        yield 'middle',valid&mid
        if e.name in ('left','right'):
            w=c.scale*span
            centre=np.median(xx)
            yield 'centre',valid&mid&(abs(x-centre)<w*.5)
            yield 'outward',valid&mid&((x-centre)*np.sign(c.R[0,2])>=w*.5)


def audit(s,e,cards,*,fraction=.0065,detail=.018,log=True):
    c,domain,sdf,z,target,valid,ratio=constraints(e,s.fixture.span*fraction)
    w=c.scale*s.fixture.span
    sigma=detail*w
    raw=domain & (valid>.8)&(target[:,:,2]>.01)
    def high(x):return x-cv2.GaussianBlur(x,(0,0),sigma)
    measured=high(target)
    ref=dict(regions(s,e,c,raw))
    report={}
    for name,card in cards.items():
        v,t=from_viewer(s,card)
        if card['cameras'][e.name]!=e.camera.record():
            raise ValueError('Different camera')
        actual,seen,d=raster_normals(c,domain.shape[::-1],v,t,normals(v,t),exterior_only=card.get('exteriorOnly',False))
        err=angle(target,actual)
        found=high(actual)
        safe=distance(seen&raw)>2.5*sigma
        summary={}
        for region,mask in ref.items():
            m=seen&mask
            ok=safe&mask
            u,vv=measured[ok],found[ok]
            align=np.sum(u*vv)
            x=float(np.sum(u*u))
            y=float(np.sum(vv*vv))
            item=dict(coverage=float(m.sum()/max(1,mask.sum())),samples=int(m.sum()),interior=int(ok.sum()),
                      angular=quantile(err[m]),depth=quantile(np.abs(d[m]-z[m])),gain=float(align/max(x,1e-8)),
                      amplitude=float(np.sqrt(y/max(x,1e-8))),correlation=float(align/max(np.sqrt(x*y),1e-8)))
            summary[region]=item
        report[name]=summary
    if log:
        print(e.name,*cards)
        for label in ref:
            def fmt(d):
                vals=(*d['angular'],*d['depth'],d['gain'],d['correlation'])
                return ' '.join(str(round(x,2)) for x in vals)
            print(label,' | '.join(fmt(all_rows[label]) for all_rows in report.values()),flush=True)
    return report


def compare(s,names,keys=('front','left','right')):
    from shape_check import plates
    cards={name:read(CACHE/name/'sculpt'/'card.json') for name in names}
    first=next(iter(cards.values()))
    if any(c['cameras']!=first['cameras'] or c.get('range')!=first.get('range') for c in cards.values()):
        raise ValueError('All candidates must share one depth and camera calibration')
    es=plates(s,first.get('calibration','optic1'))
    return {e.name:audit(s,e,cards) for e in es if e.name in keys}
