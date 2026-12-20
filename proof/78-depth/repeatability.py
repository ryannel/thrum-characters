"""Count incompatible intervals, even allowing a different global calibration.

Hold the first map fixed at its independently frozen scale. An extremely
generous second map may send *each* distinct palette value to any single
distance. This relaxes every possible global affine conversion. It never
moves a pixel. If two rays with the same repeated code have first z values
more than four tolerances apart, even that relaxation cannot fit both.
"""
import cv2
import sys
import numpy as np
from PIL import Image
from common import HERE,read,sha,save
from data import paths,depth_file
from fields import native
from clay.observations import DENSE
from clay.score import Fixture,windows
from turnaround.fields import measurement
from multifit import depth_axis
from depth.rays import digest


def best_codes(first,second,tolerance):
    if not len(first) or first.shape!=second.shape or tolerance<=0:
        raise ValueError('Nonempty matched observations required')
    a,x = np.unique(first,return_inverse=True)
    b,y = np.unique(second,return_inverse=True)
    h = np.bincount(x*len(b)+y,minlength=len(a)*len(b)).reshape(len(a),len(b))
    cumulative = np.vstack([np.zeros((1,len(b)),int),np.cumsum(h,axis=0)])
    end = np.searchsorted(a,a.astype(float)+4*tolerance,side='right')
    most = (cumulative[end]-cumulative[:-1]).max(0)
    losses = h.sum(0)-most
    result = dict(total=len(first),atLeast=int(losses.sum()),secondLevels=len(b),
                  multiple=int((losses>0).sum()))
    if losses.max():
        i = losses.argmax()
        r = (second==b[i])
        mass = max(1,(losses[i]+1)//2)
        ix = np.flatnonzero(r)
        s = ix[np.argsort(first[r],kind='stable')]
        lo,hi = int(s[mass-1]),int(s[-mass])
        # Each end has at least mass occurrences and, by maximality,
        # their union cannot be contained in a single 4T window.
        assert float(first[hi])-float(first[lo])>4*tolerance and second[hi]==second[lo]
        result['witness'] = dict(value=float(b[i]),indices=[lo,hi],massAtEitherEnd=mass,
                              total=int(r.sum()),minimumFailures=int(losses[i]))
    return result


def compare(name,first,second):
    _,atlas,_,cal = paths(name,first)
    reg = read(cal/'cameras.json')
    test = HERE/name/(second+'-conflicts.json')
    baseline = read(test)
    tolerance = read(HERE/'tolerances.json')['limits']['depth']['toleranceSpan']*reg['span']
    fixture = Fixture.load(cal,reg)
    raw = depth_file(name,second,None)
    report = dict(comparison=sha(test),maps=[first,second],toleranceMm=tolerance,depth=sha(raw),views={})
    meta = read(paths(name,second)[-1]/'cameras.json')
    assert report['depth']==meta['inputs']['depth'] and meta['inputs']['sheet']==reg['inputs']['sheet']
    with Image.open(raw) as image:
        for i,k in enumerate(DENSE):
            key = 'atlasFront' if k=='front' and 'atlasFront' in reg['views'] else k
            a,b = (measurement(native(name,o),key) for o in (first,second))
            assert a.camera.record()==b.camera.record()
            common = a.valid&b.valid
            errors = b.z-a.z
            bad = common&(abs(errors)>2*tolerance)
            assert int(bad.sum())==baseline[k]['disjoint'] and int(common.sum())==baseline[k]['common']
            crop = read(atlas/'review.json')['cells'][i]['crop']
            codes = depth_axis(np.asarray(image.crop(crop).convert('RGB')))
            coeff = meta['views'][key]['calibration']
            assert np.array_equal((codes*coeff['scale']+coeff['bias']).astype('f'),b.z)
            result = best_codes(a.z[common],codes[common],tolerance)
            assert result['atLeast']<=bad.sum()
            if 'witness' in result:
                w = result['witness']
                yy,xx = np.where(common)
                w['points'] = []
                for ix in w.pop('indices'):
                    x,y = xx[ix],yy[ix]
                    z = float(a.z[y,x])
                    w['points'].append(dict(x=int(x),y=int(y),z=z,otherZ=float(b.z[y,x]),
                                        possibleOtherZ=[z-2*tolerance,z+2*tolerance]))
            result.update(disjoint=int(bad.sum()),commonMask=digest(common),regions={})
            for label,region in windows(a,fixture,common).items():
                if region is None:
                    continue
                (x,y),box,m = region
                rejected = bad[box]&m
                stats = dict(count=int(m.sum()),disjoint=int(rejected.sum()),mask=digest(m),
                    medianMm=float(np.median(abs(errors[box][m]))),
                    signedMm=float(np.median(errors[box][m])))
                if rejected.any():
                    distance = cv2.distanceTransform(np.pad(rejected.astype('uint8'),1),
                                         cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
                    iy,ix = np.unravel_index(distance.argmax(),m.shape)
                    u,v = int(x+ix),int(y+iy)
                    stats['witness'] = dict(x=u,y=v,firstZ=float(a.z[v,u]),secondZ=float(b.z[v,u]),
                                            radiusPx=float(distance[iy,ix]))
                result['regions'][label] = stats
            report['views'][k] = result
            print(name,second,key,'disjoint',result['disjoint'],'code bound',result['atLeast'],flush=True)
    report['totals'] = {field:sum(r[field] for r in report['views'].values()) for field in
                        ('total','disjoint','atLeast')}
    print(first,second,report['totals'],flush=True)
    save(HERE/name/(second+'-intervals.json'),report)


if __name__=='__main__':
    check = best_codes(np.array([0.,1.,4.,5.,8.]),np.zeros(5),1.)
    assert check['atLeast']==2
    for first,second in [('alternative','repeat'),('saved','same'),('wide','wide-repeat')]:
        compare('orla',first,second)
