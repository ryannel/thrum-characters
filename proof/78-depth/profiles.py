"""Silhouette excess and signed profile rows. Evaluation only, fixed source rays."""
import sys
import cv2
from common import HERE, CACHE, read, save, sha, np
from compare import check_export
from depth.rays import interior, digest
from render import Source
from raster import raster


def quantiles(values):
    if not len(values):
        return None
    absolute = np.abs(values)
    return dict(n=len(values),median=float(np.median(absolute)),
                p95=float(np.percentile(absolute,95)),maximum=float(absolute.max()),
                signedMedian=float(np.median(values)),signedMean=float(np.mean(values)))


def profile_rows(camera,domain,rendered,span,p):
    """First and last occupied pixel on fixed, horizontal rows.

    Compare both after one pixel of rim removal. A positive residual means
    the export extends forwards past the observed outline. Allow the same
    camera roll and pitch in both projections, without straightening either.
    """
    if domain.shape!=rendered.shape or abs(camera.R[0,2])<.9:
        raise ValueError('Expected a common side view')
    left = camera.R[0,2]<0
    def first(mask):
        return np.argmax(mask if left else mask[:,::-1],axis=1)
    scale = camera.scale
    delta = first(domain)-first(rendered)
    line = (np.arange(len(domain))-camera.offset[1])/scale
    # Vertical heights in the camera plane, from the origin of the rig.
    # These are silhouette samples. They need not be the same 3D points as
    # the centre of the transverse ruler, particularly in a pitched camera.
    ref = domain.any(1)
    hit = rendered.any(1)
    def row(y):
        i = int(np.rint(camera.offset[1]+y*scale))
        if 0<=i<len(ref) and hit[i] and ref[i]:
            return dict(row=i,deltaPixels=int(delta[i]),forwardMm=delta[i]/scale)
        return None
    result = dict(line19=row(19.*span/62.5),sections={})
    edges = [0., *(-p[[5,2,17,152],1])]
    for k,i,j in zip(('bridge','tip','mouth','chin'),edges[:-1],edges[1:],strict=True):
        take = ref & (line>=i) & (line<j)
        result['sections'][k] = dict(start=i,end=j,rows=int(take.sum()),
            missing=int((take & ~hit).sum()),covered=quantiles(delta[take & hit]/scale))
    r0 = max(0,int(np.floor(camera.offset[1]-.65*span*scale)))
    r1 = min(len(ref),int(np.ceil(camera.offset[1]+2.*span*scale)))
    result.update(originRow=r0,offsetY=camera.offset[1],pixelsPerMm=scale,
        mirrored=not left,deltaPixels=[int(x) if ok else None
           for x,ok in zip(delta[r0:r1],(ref&hit)[r0:r1],strict=True)],
        referenceColumns=[int(x) if ok else None for x,ok in
            zip(first(domain)[r0:r1],ref[r0:r1],strict=True)])
    return result


def outline(camera,domain,hit):
    rendered = interior(hit>=0)
    def outside(lhs,rhs):
        unmatched = lhs & ~rhs
        edge = lhs & ~interior(lhs)
        distance = cv2.distanceTransform((~rhs).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        return dict(total=int(lhs.sum()),outside=int(unmatched.sum()),
                    outsideMm2=float(unmatched.sum()/camera.scale**2),
                    edgeDistance=quantiles(distance[edge]/camera.scale),
                    excessDistance=quantiles(distance[unmatched]/camera.scale))
    return dict(source=digest(domain),rendered=digest(rendered),
                overlap=float((rendered&domain).sum()/(rendered|domain).sum()),
                spill=outside(rendered,domain),miss=outside(domain,rendered)),rendered


def compare(source,methods):
    captures = source.reg
    out = dict(calibration=sha(source.cal/'cameras.json'),evidence=sha(source.native/'registration.json'),
               cameras={},methods={k:dict(glb=sha(path),views={}) for k,path in methods.items()})
    assert captures==read(source.cal/'cameras.json')
    for key in dict.fromkeys((*source.main,'front')):
        domain,valid,z = source.domain(key)
        cam = source.camera(key)
        out['cameras'][key] = cam.record()
        for label,path in methods.items():
            v,t = source.fixture.geometry(path)[0]
            hit,_,_ = raster(cam.project(v),t,*source.shape(key))
            rec,rendered = outline(cam,domain,hit)
            assert rec['source']==source.raw['views'][key]['source']
            if key in ('left','right'):
                rec['profile'] = profile_rows(cam,domain,rendered,source.fixture.span,source.fixture.points)
                line = rec['profile']['line19']
                avg = rec['profile']['sections']['bridge']['covered']
                print(source.name,source.target,label,key,'line19',round(line['forwardMm'],3),
                      'median',round(avg['signedMedian'],3),'spill',round(rec['spill']['outsideMm2']),flush=True)
            out['methods'][label]['views'][key] = rec
    return out


def run(name,kind):
    source = Source(name,kind)
    labels = (['legacy','disabled','off-checked','four-checked','ten-checked'] if kind=='saved'
              else ['solo-checked','directOff-checked','directFour-checked','direct-checked'])
    methods = {m:check_export(name,m) for m in labels}
    method = 'ten' if kind=='saved' else 'direct'
    band = CACHE/name/'bands'/method/'verified/clay.glb'
    if band.exists():
        assert sha(band)==read(HERE/name/'bands'/(method+'-verified-scores.json'))['glb']
        methods[method+'-bands'] = band
    save(HERE/name/(kind+'-outlines.json'),compare(source,methods))


if __name__=='__main__':
    for job in sys.argv[1:]:
        run(*job.split('/'))
