"""Spatial dependence of depth error from the registered repeat pair alone.

Compute a robust analogue of a semivariogram in each camera. Use the same
common native support and the same metric scale as the original noise test.
The thinning step applies to pair centres, never to the source depth grid.
"""
from common import HERE,read,sha,np,save
from fields import native
from turnaround.fields import measurement
from depth.rays import digest
from clay.observations import DENSE


def distances(z,valid,pitch,span):
    # Take one centre per square with side 1/100 span. Compare to the
    # native horizontal and vertical neighbours at each physical separation.
    stride = max(1,round(span*pitch/100))
    i,j = np.where(valid[::stride,::stride])
    i,j = i*stride,j*stride
    h,w = valid.shape
    sample = z[i,j]
    centre = float(np.median(sample))
    scale = float(np.median(abs(sample-centre)))
    radii = np.unique(np.maximum(1,np.rint(pitch*span*np.geomspace(.001,1,55))).astype(int))
    data = []
    for r in radii:
        x = j+r
        y = i+r
        ix = (x<w)&valid[i,x.clip(max=w-1)]
        iy = (y<h)&valid[y.clip(max=h-1),j]
        delta = np.r_[sample[ix]-z[i[ix],x[ix]],sample[iy]-z[y[iy],j[iy]]]
        if len(delta):
            deviation = float(np.median(abs(delta)))
            data.append(dict(pixels=r,mm=r/pitch,n=len(delta),absoluteMedianMm=deviation))
    length = next((p['mm'] for p in data if p['absoluteMedianMm']>=scale),None)
    return dict(stride=stride,n=len(i),centreMm=centre,madMm=scale,variogram=data,firstMm=length)


def measure():
    a,b = [native('orla',k) for k in ('alternative','repeat')]
    report = read(HERE/'tolerances.json')
    span = report['span']
    output = dict(tolerances=sha(HERE/'tolerances.json'),span=span,first=sha(a/'registration.json'),
                  second=sha(b/'registration.json'),cameras={})
    for key in DENSE:
        k = 'atlasFront' if key=='front' else key
        before,after = measurement(a,k),measurement(b,k)
        assert before.camera.record()==after.camera.record()
        shared = before.valid & after.valid
        assert report['repeat'][key]['mask']==digest(shared)
        row = distances(before.z-after.z,shared,before.camera.scale,span)
        output['cameras'][k] = row
        print(k,row['n'],'centres, scale',round(row['madMm'],3),'first mm',row['firstMm'],flush=True)
    # A curve that never crosses is right-censored at the largest distance
    # tested. It can still participate if both central ranks are observed.
    lengths = [x['firstMm'] for x in output['cameras'].values()]
    lower = [r if r is not None else x['variogram'][-1]['mm']
             for r,x in zip(lengths,output['cameras'].values(),strict=True)]
    upper = [r if r is not None else np.inf for r in lengths]
    if not np.isfinite(np.median(upper)) or np.median(lower)!=np.median(upper):
        raise ValueError('Median distance is not identifiable')
    output.update(lengthMm=np.median(upper),crossings=int(np.isfinite(upper).sum()))
    print('Median distance',output['lengthMm'],'mm, fraction of span',output['lengthMm']/span)
    save(HERE/'correlation.json',output)


if __name__=='__main__':
    measure()
