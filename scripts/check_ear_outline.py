"""Report fitted ear ends and the full two-way silhouette error.

The frontal observation is part of fitting. This measures the exported
geometry against it at each resolution. Missing or cropped landmarks
are unavailable. A cheek edge in line with a pinna is a poor proxy for
where the pinna stops, so report endpoint agreement separately.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from chin_pad import sagittal
from exported import parse
from capture_set import digest
from skincam import silhouette
from raster import read,raster

STEP=.25
HEIGHTS=np.arange(-30.,80.,STEP)


def endpoints(width):
    slope=gaussian_filter1d(width,1.25/STEP,order=1)/STEP
    out=[]
    for a,b,signal in [(-21.,17.,slope),(24.,74.,-slope)]:
        use=(a<HEIGHTS)&(HEIGHTS<b)
        i=np.argmax(np.where(use,signal,-np.inf))
        if signal[i]<=.45 or min(HEIGHTS[i]-a,b-HEIGHTS[i])<.75:return
        out.append(HEIGHTS[i])
    return np.array(out)


def comparison(target,projected):
    a=endpoints(target)
    b=endpoints(projected)
    row={'observedMm':a.tolist() if a is not None else None,
         'exportedMm':b.tolist() if b is not None else None}
    if a is None or b is None:return row
    row['errorMm']=(b-a).tolist()
    region=(HEIGHTS>min(a[0],b[0])-5)&(HEIGHTS<max(a[1],b[1])+5)
    def points(x):return np.c_[x[region],HEIGHTS[region]]
    p,q=points(target),points(projected)
    def metrics(x,y):
        d=cKDTree(y).query(x)[0]
        return dict(meanMm=float(d.mean()),p95Mm=float(np.percentile(d,95)),peakMm=float(d.max()))
    return dict(**row,observationToExport=metrics(p,q),exportToObservation=metrics(q,p))


def attachment(photo,mesh,px):
    """Compare the top edge at fixed *photographic* columns.

    The face can occupy an entire column above a fused rim. Count those
    missed crossings, and the extra solid area, even if the remaining
    matched columns get better. The full window is in the source grid.
    """
    def downward(mask):
        hits=mask[1:]&~mask[:-1]
        # A temple can be visible above the rim. Use the crossing closest
        # to the target height, independently of the exported geometry.
        index=np.arange(1,len(mask))[:,None]
        distance=abs(index-.5*(len(mask)-1))
        y=np.argmin(np.where(hits,distance,np.inf),axis=0)+1
        return y,hits.any(0)
    a,valid=downward(photo)
    if not valid.any():return
    b,found=downward(mesh)
    def describe(cols):
        active=valid&cols
        if not active.any():return
        both=active&found
        delta=(b[both]-a[both])/px
        return dict(columns=int(active.sum()),missing=int((active&~found).sum()),
                    meanAbsoluteMm=float(np.mean(abs(delta))) if len(delta) else None,
                    signedMeanMm=float(np.mean(delta)) if len(delta) else None,
                    extraAreaMm2=float((mesh&~photo)[:,active].sum()/px**2),
                    lostAreaMm2=float((photo&~mesh)[:,active].sum()/px**2))
    inner=np.arange(len(valid))<len(valid)/2.
    return dict(pixelsPerMm=float(px),root=describe(inner),rim=describe(~inner))


def window(width,mask,centre,px,side):
    """Measure from the temple towards the free rim on each side."""
    ends=endpoints(width)
    if ends is None:return
    upper,lower=ends
    span=lower-upper
    inner=width[(HEIGHTS>=upper-span/6.)&(HEIGHTS<upper)].min()
    outer=width[(HEIGHTS>=upper)&(HEIGHTS<upper+span/2.)].max()
    if (outer-inner)*px<10.:return
    # Leave the lateral quarter out. At the outermost turning point the
    # column measures how far the ear sticks out, not its upper edge.
    x=np.arange(int(np.ceil(inner*px)),int(np.floor((inner+.75*(outer-inner))*px)))
    pad=round(span*px/6.)
    y=np.arange(-pad,pad+1)+int(round(centre[1]+upper*px))
    x=int(round(centre[0]))+side*x
    if y.min()<0 or y.max()>=len(mask) or x.min()<0 or x.max()>=mask.shape[1]:return
    return mask[y[:,None],x]>0,centre-[x[0],y[0]],px


def photograph(folder,span,windows=None):
    img=read(folder/'front.png')
    mask=silhouette(img,read(folder/'mask.png'))
    eyes=np.array(json.loads((folder/'front.points.json').read_text())['points'])[[468,473],:2]
    centre=eyes.mean(0)
    px=(eyes[1,0]-eyes[0,0])/span
    if not np.isfinite(eyes).all() or px<=0:raise ValueError('Missing pupil frame')
    rows=np.rint(centre[1]+HEIGHTS*px).astype(int)
    if rows.min()<0 or rows.max()>=len(mask):return {}
    pts=mask[rows]>0
    if not pts.any(1).all():return {}
    output={}
    for s in (-1,1):
        gap=np.argmax(pts[:,::-s],axis=1)
        if gap.min()==0:continue
        origin=centre[0] if s<0 else pts.shape[1]-1-centre[0]
        output[s]=gaussian_filter1d((origin-gap)/px,.45/STEP)
        if windows is not None:windows[s]=window(output[s],mask,centre,px,s)
    return output


def measure(folder,level,seen,windows=None):
    info=json.loads((folder/'asset.json').read_text())
    path=folder/f'lod{level}.glb'
    v,tri,_=dict(parse(path,['Face'],neutral=True))['Face']
    p=(v-info['eye'])*(info.get('pupilSpanMm',62.5)/info['ipd'])
    if not np.isfinite(p).all():raise ValueError('Non-finite face')
    edges=np.unique(np.sort(np.c_[tri.ravel(),np.roll(tri,1,1).ravel()],axis=1),axis=0)
    out={}
    for s,key in ((-1,'right'),(1,'left')):
        if s not in seen:
            out[key]=None
            continue
        select=(s*p[edges,0]).max(1)>0
        projected=sagittal(np.c_[p[:,2],-p[:,1],p[:,0]*s],edges[select],HEIGHTS)[0]
        out[key]=comparison(seen[s],gaussian_filter1d(projected,.45/STEP))
        box=windows.get(s) if windows else None
        if box:
            photo,offset,px=box
            coords=p*[s*px,-px,1.]+[offset[0]*s,offset[1],0.]
            mask=raster(coords,tri,photo.shape[1],photo.shape[0])[0]>=0
            out[key]['upperJunction']=attachment(photo,mask,px)
    return dict(lod=level,mesh=digest(path),ears=out)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--folder',type=Path,default=ROOT/'web/public/characters')
    a.add_argument('--source',type=Path,default=ROOT/'sources')
    a.add_argument('--out',type=Path,required=True)
    opt=a.parse_args()
    reports={}
    for name in opt.names:
        folder=opt.folder/name
        info=json.loads((folder/'asset.json').read_text())
        ref=opt.source/name
        windows={}
        seen=photograph(ref,info.get('pupilSpanMm',62.5),windows)
        reports[name]=dict(observations={f:digest(ref/f) for f in ('front.png','mask.png','front.points.json')},
                           levels=[measure(folder,n,seen,windows) for n in range(3)])
        for r in reports[name]['levels']:
            print(name,r['lod'],{k:np.round(d['errorMm'],2).tolist() if d and 'errorMm' in d else None
                                 for k,d in r['ears'].items()})
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    opt.out.write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n')
