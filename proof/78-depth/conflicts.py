"""Small falsifiable examples of disagreement, independent of any candidate."""
import cv2
import numpy as np
from PIL import Image
from common import HERE, ROOT, read, save, sha
from fields import native
from data import paths
from experiment import FREEZE,verify
from clay.observations import component,DENSE
from clay.score import Fixture,windows
from depth.rays import interior,digest
from depth.evaluate import patches
from turnaround.capture import plate
from turnaround.fields import measurement,distribution


def repeat(one,two,name='orla'):
    """Two incompatible scalar intervals on literally the same camera pixel."""
    outputs = {}
    cutoff = read(HERE/'tolerances.json')['limits']['depth']['toleranceMm']
    extra = 'atlasFront' in read(native(name,one)/'registration.json')['views']
    for k in DENSE:
        key = 'atlasFront' if k=='front' and extra else k
        a,b = [measurement(native(name,s),key) for s in (one,two)]
        if a.camera.record()!=b.camera.record() or a.z.shape!=b.z.shape:
            raise ValueError('Different sensors')
        mask = a.valid&b.valid
        error = abs(a.z-b.z)
        bad = mask&(error>2*cutoff)
        data = dict(pair=[one,two],key=key,common=int(mask.sum()),disjoint=int(bad.sum()),
                    fraction=float(bad.sum()/mask.sum()),differenceMm=distribution(error[mask]),
                    components=patches(bad),toleranceMm=cutoff)
        if bad.any():
            # Pick the most interior contradictory pixel, away from aliasing.
            d = cv2.distanceTransform(bad.astype('uint8'),cv2.DIST_L2,5)
            y,x = np.unravel_index(d.argmax(),d.shape)
            intervals = [[z-cutoff,z+cutoff] for z in (float(a.z[y,x]),float(b.z[y,x]))]
            data['witness'] = dict(x=int(x),y=int(y),zMm=[a.z[y,x],b.z[y,x]],intervals=intervals,
                                   interiorRadiusPx=d[y,x],camera=a.camera.record())
            assert min(pair[1] for pair in intervals)<max(pair[0] for pair in intervals)
        outputs[k] = data
    print(one,two,'disjoint matched rays',sum(a['disjoint'] for a in outputs.values()),'of',
          sum(a['common'] for a in outputs.values()),flush=True)
    save(HERE/name/(two+'-conflicts.json'),outputs)


def clearance(view,peer,outline,limit):
    """Can ANY point on a source ray within tolerance land inside the peer silhouette?

    The peer image of an interval on an orthographic ray is a segment. Bound
    the distance to the nearest foreground pixel under motion to either end
    and rounding, with one additional antialias pixel. Ignore clipped segments.
    """
    cam = peer.camera
    radius = limit*cam.scale*np.linalg.norm(cam.R[:2]@view.camera.R[2])
    rounding = np.sqrt(2.) # two half diagonals including foreground footprint
    dist = cv2.distanceTransform((~outline).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    height,width = dist.shape
    canvas = np.full(view.z.shape,np.nan,'f')
    for start in range(0,len(view.z),128):
        y,x = np.where(view.valid[start:start+128])
        y += start
        p = view.camera.unproject(np.column_stack([x,y,view.z[y,x]]))
        u,v,_ = cam.project(p).T
        pad = radius+rounding+1.
        ok = (u>pad)&(u<width-1-pad)&(v>pad)&(v<height-1-pad)
        i,j = np.rint(u[ok]).astype(int),np.rint(v[ok]).astype(int)
        canvas[y[ok],x[ok]] = (dist[j,i]-pad)/cam.scale
    return canvas


def conflicts(name,cohort):
    _,atlas,_,cal = paths(name,cohort)
    reg = read(cal/'cameras.json')
    fixture = Fixture.load(cal,reg)
    cutoff = read(HERE/'tolerances.json')['limits']['depth']['toleranceSpan']*fixture.span
    dest = native(name,cohort)
    rec = read(dest/'registration.json')
    labels = ['atlasFront' if 'atlasFront' in reg['views'] else 'front','left','rear','right']
    obs = {k:measurement(dest,k,rec) for k in labels}
    silhouettes = {}
    with Image.open(plate(atlas)) as img:
        for i,k in enumerate(labels):
            box = read(atlas/'review.json')['cells'][i*2]['crop']
            c = component(np.asarray(img.crop(box).convert('RGB')).min(2)<220)
            if digest(interior(c))!=rec['views'][k]['source']:
                raise ValueError('Different outline for '+k)
            silhouettes[k] = c
    if 'atlasFront' in labels:
        obs['front'] = measurement(dest,'front',rec)
    study = dict(design=sha(FREEZE),calibration=sha(cal/'cameras.json'),limitMm=cutoff,views={})
    for key,view in obs.items():
        bad = np.zeros_like(view.valid)
        exposure = np.zeros_like(bad)
        rois = windows(view,fixture,view.valid)
        peers = {}
        for other in labels:
            b = obs[other]
            if abs(view.camera.R[2]@b.camera.R[2])>=np.cos(np.pi/8):
                continue
            lower = clearance(view,b,silhouettes[other],cutoff)
            tested = np.isfinite(lower)
            contradiction = lower>0.
            entry = dict(checked=int(tested.sum()),clipped=int((view.valid&~tested).sum()),
                impossible=int(contradiction.sum()),components=patches(contradiction),
                excessMm=distribution(lower[contradiction]))
            if contradiction.any():
                y,x = np.unravel_index(np.nanargmax(lower),lower.shape)
                p = view.camera.unproject(np.array([x,y,view.z[y,x]]))
                ends = p+np.outer([-cutoff,cutoff],view.camera.R[2])
                entry['example'] = dict(x=x,y=y,z=view.z[y,x],peerSegment=b.camera.project(ends)[:,:2],
                                        clearanceMm=lower[y,x])
            peers[other] = entry
            bad |= contradiction
            exposure |= tested
        regions = {}
        for k,r in rois.items():
            if r is not None:
                _,box,m = r
                regions[k] = dict(valid=int(m.sum()),checked=int((m&exposure[box]).sum()),
                                  impossible=int((m&bad[box]).sum()))
        item = dict(valid=int(view.valid.sum()),impossible=int(bad.sum()),checked=int(exposure.sum()),
                    fraction=float(bad.sum()/view.valid.sum()),peers=peers,regions=regions)
        study['views'][key] = item
        print(name,cohort,key,item['impossible'],'of',item['valid'],'cannot project inside both orthogonal masks',
              flush=True)
    save(HERE/name/(cohort+'-incompatibility.json'),study)


if __name__=='__main__':
    verify()
    repeat('alternative','repeat')
    repeat('saved','same')
    if (HERE/'range-noise.json').exists():
        repeat('wide','wide-repeat')
    for subject in read(HERE/'cases.json'):
        for target in ('saved','direct'):
            conflicts(subject,target)
