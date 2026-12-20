"""Paired step positions in two independently gauged, parallel frontal fields."""
import sys
from common import np,HERE,read,sha,save
from render import Source
from turnaround.fields import measurement
from clay import score


def edge(source,window,axis,tolerance):
    if window is None:
        return np.full(len(source.z),np.nan)
    region = np.zeros_like(source.valid)
    _,crop,roi = window
    region[crop] = roi
    # Compare the same physical aperture on the frozen scaffold. Each
    # candidate step must straddle two directly observed, adjacent pixels.
    valid = source.valid
    assess = (region[:,1:]|region[:,:-1]) & valid[:,1:] & valid[:,:-1]
    strength = np.where(assess,axis*np.diff(source.z,axis=1),0.)
    i = strength.argmax(axis=1)
    pitch = source.camera.scale
    position = (i+.5-source.camera.offset[0])/pitch
    return np.where(strength.max(axis=1)>2.*tolerance,position,np.nan)


def compare(name):
    s = Source(name,'saved')
    tolerance = read(HERE/'tolerances.json')['limits']['depth']['toleranceSpan']*s.fixture.span
    v,p = [measurement(s.native,k,s.raw) for k in ('atlasFront','front')]
    assert np.array_equal(v.camera.R,p.camera.R)
    def rows(view):
        mask = s.domain(view.name)[0]
        return score.windows(view,s.fixture,mask)
    a,b = rows(v),rows(p)
    height = (np.arange(len(v.z))-v.camera.offset[1])/v.camera.scale
    j = np.rint(height*p.camera.scale+p.camera.offset[1]).astype(int)
    valid = (j>=0)&(j<len(p.z))
    note = dict(calibration=sha(s.cal/'cameras.json'),evidence=sha(s.native/'registration.json'),
                thresholdMm=2*tolerance,bands={})
    for k,axis in [('earA',1),('earB',-1)]:
        x = edge(v,a[k],axis,tolerance)
        y = edge(p,b[k],axis,tolerance)
        d = np.where(valid,y[j.clip(0,len(y)-1)]-x,np.nan)
        i = np.flatnonzero(np.isfinite(d))
        result = dict(sheet=int(np.isfinite(x).sum()),portrait=int(np.isfinite(y).sum()),paired=len(i))
        if len(i):
            space = .5/v.camera.scale+.5/p.camera.scale
            result.update(median=float(np.median(abs(d[i]))),p95=float(np.percentile(abs(d[i]),95)),
                         signedMedian=float(np.median(d[i])),halfPixelSum=space,
                         overSampling=int((abs(d[i])>space).sum()),
                         rows=np.c_[i,j[i],x[i],y[j[i]],d[i]])
        note['bands'][k] = result
        print(name,k,{a:b for a,b in result.items() if a!='rows'})
    save(HERE/name/'front-edges.json',note)


if __name__=='__main__':
    for name in sys.argv[1:]:
        compare(name)
