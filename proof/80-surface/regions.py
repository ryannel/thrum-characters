"""Report-only image regions. Generate from each source before loading a candidate."""
import cv2
from run_pair import Pair,CACHE,read,unpack,save,np,sys
from inspect_pair import render
from depth.inspection import stats,angle
from scan import directory
from align import FIT,CHECK
from raster import sample
from beard import LIPS,OVAL,NOSE
from depth.rays import digest
from pathlib import Path

BROWS=[[70,63,105,66,107,55,65,52,53,46],[300,293,334,296,336,285,295,282,283,276]]
LIDS=[[33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246],
      [263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466]]


def areas(points,domain,pitch,span):
    def region(groups,pad=0,line=False):
        result=np.zeros(domain.shape,'uint8')
        for ids in groups:
            poly=np.rint(points[ids]).astype('int32')
            if line:cv2.polylines(result,[poly],True,1,max(1,round(pad*2*span*pitch)))
            else:cv2.fillPoly(result,[poly],1)
        if pad and not line:
            result=np.uint8(cv2.distanceTransform(1-result,cv2.DIST_L2,5)<=pad*span*pitch)
        return domain&(result>0)
    # All geometry tests use the complete mask. These labels give descriptive
    # context for high residuals, including visible skin, not hair segmentation.
    broad=region([OVAL],.065)
    below=np.arange(domain.shape[0])[:,None]>=points[2,1]
    nose=region([NOSE],.012)
    mouth=region([LIPS],.025)
    lower=domain&broad&below&~mouth&~nose
    brow=region(BROWS,.032)
    lid=region(LIDS,.026,True)&~brow
    return {'lowerFace':lower,'brows':brow,'lidMargins':lid,'lips':mouth,
            'remainder':domain&~(lower|brow|lid|mouth),'full':domain}


def cameras(p,tag):
    from depth.section import Portrait,Section
    report=read(CACHE/(tag+'-report.json'))
    if report['export']!=read(CACHE/(tag+'-card.json'))['key']:raise ValueError('Different mesh')
    p.f=Portrait(**report['portrait'])
    p.c=Portrait(**report['camera'])
    p.section=Section(p.f,p.c)


def audit_pitch(p, key):
    """Use one pitch per source across all candidates, including camera ablations."""
    initial=CACHE/'paired.json'
    if initial.exists():
        return read(initial)['first' if key=='front' else 'second']['scale']
    return (p.registered[0] if key=='front' else p.registered[1]).scale


def summary(p,tag):
    cameras(p,tag)
    # Regions stay at the original sensor pitch, even for a lens ablation.
    pitch=audit_pitch(p,p.key)
    roi=areas(p.b,p.domain,pitch,p.span)
    with np.load(p.s.native/'left45.npz') as data:
        valid=data['normalValid']
        zv=data['valid']
    target=p.normalb
    actual=np.load(directory(p.s)/(p.key+'-decoded.npz'))['raw']
    # Audit the high-frequency variation present in the input, independently
    # from any change in fit. Use the same physical fraction on both sensors.
    from resolution import blur
    sigma=.005*p.span*pitch
    base=blur(target,valid,sigma)
    source=angle(target,base)
    q,t,n=unpack(read(CACHE/(tag+'-card.json')))
    h,z,pred,geometry=render(p.c,p.f,(p.w,p.h),q,t,n,geom=True)
    nd=(h>=0)&valid
    d=(h>=0)&zv
    err=angle(target,pred)
    gg=angle(target,geometry)
    broad=angle(blur(target,nd,p.span*pitch*.025),blur(pred,nd,p.span*pitch*.025))
    results={}
    for key,sel in roi.items():
        use=sel&nd
        report=dict(mask=digest(sel),pixels=int(sel.sum()),distanceToLocalMean=stats(source[sel&valid]),
                    depth=stats((z-actual)[sel&d]),missing=int((sel&(h<0)).sum()),
                    error=stats(err[use]),broad=stats(broad[use]),mesh=stats(gg[use]),
                    over45=int((use&(err>45)).sum()))
        results[key]=report
        print(key,report['pixels'],report['over45'],*(round(report[c]['p95'],2) for c in
            ('distanceToLocalMean','error','broad','mesh','depth')))
    folder=Path(__file__).parent/'transfer'/p.s.name
    folder.mkdir(exist_ok=True,parents=True)
    save(folder/(p.s.variant+'-'+tag+'-regions.json'),dict(subject=p.s.name,
        sheet=p.s.raw['inputs']['sheet'],variant=p.s.variant,mesh=read(CACHE/(tag+'-card.json'))['key'],
        yaw=np.degrees(np.arctan2(p.c.R[2,0],p.c.R[2,2])),regions=results))


if __name__=='__main__':summary(Pair(sys.argv[1]),sys.argv[2])
