"""One fixed source-only mask of gentle horizontal and vertical chords."""
from common import np,HERE,read,sha,save
from depth.rays import digest
from depth.evaluate import summarize
from depth.chords import integral
import cv2


def continuous(valid,step,axis):
    shape=[1,1]
    shape[axis]=4*step+1
    kernel=np.ones(shape,dtype=np.uint8)
    return cv2.erode(valid.astype(np.uint8),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)>0


def heights(z,step,axis):
    """Signed centre height relative to the endpoints. Positive towards viewer."""
    values=np.moveaxis(z,axis,-1)
    result=np.full(values.shape,np.nan)
    r=2*step
    result[...,r:-r]=values[...,r:-r]-.5*(values[...,:-2*r].astype(float)+values[...,2*r:])
    return np.moveaxis(result,-1,axis)


def mask(m,step,axis,tolerance):
    if step<1 or axis not in (0,1):
        raise ValueError('Need a sampled horizontal or vertical line')
    nz=m.normal[...,2]
    base=continuous(m.valid,step,axis)
    known=continuous(m.valid&(nz>=.5),step,axis)
    h=heights(m.z,step,axis)
    within=known&(abs(h)<=tolerance)
    active=np.moveaxis(within,axis,-1)
    slopes=np.moveaxis(m.normal,axis,1)
    good=np.zeros(active.shape,dtype=bool)
    radius=2*step/m.camera.scale
    for start in range(0,len(active),128):
        y,x=np.where(active[start:start+128])
        y+=start
        n=slopes[y[None,:],x[None,:]+np.arange(-2,3)[:,None]*step].astype(float)
        est=-integral(n,radius*axis,radius*(1-axis))
        good[y,x]=abs(est)<=tolerance
    result=np.moveaxis(good,-1,axis)
    audit=dict(sourceValid=int(m.valid.sum()),depthLine=int(base.sum()),incidenceLine=int(known.sum()),
               flatDepth=int(within.sum()),flatBoth=int(result.sum()),mask=digest(result),radius=radius)
    return result,audit


def measure(z,selected,step,axis,tolerance):
    valid=continuous(np.isfinite(z),step,axis)
    h=heights(z,step,axis)
    h[~valid]=np.nan
    report=summarize(h,selected,tolerance)
    if report.get('covered'):
        v=np.where(selected&valid,abs(h),-np.inf)
        y,x=np.unravel_index(v.argmax(),v.shape)
        d=np.arange(-2,3)*step
        report.update(worst=dict(x=int(x),y=int(y),signed=h[y,x],five=z[y+(1-axis)*d,x+axis*d]))
    return report,selected&(abs(h)<=tolerance)


def compare(n,kind,variant):
    from render import Source
    from compare import check_export
    from isolated import location
    from turnaround.fields import measurement
    s=Source(n,kind)
    scores=HERE/n/variant/(kind+'-scores.json')
    data=read(scores)
    limits=read(HERE/'tolerances.json')['limits']
    assert data['evidence']==sha(s.native/'registration.json') and data['limits']==limits
    base='ten-checked' if kind=='saved' else 'direct-checked'
    off='off-checked' if kind=='saved' else 'directOff-checked'
    methods=[base,off]+(['legacy'] if kind=='saved' else [])
    files={k:check_export(n,k) for k in methods}
    files[variant]=location(n,kind,variant).with_name('checked')/'clay.glb'
    assert data['glb']==sha(files[variant]) and data['parent']==sha(files[base])
    meshes={k:s.fixture.geometry(file)[0] for k,file in files.items()}
    output=dict(variant=variant,protocol=sha(HERE/'rim-protocol.md'),program=sha(HERE/'flat_lines.py'),
                score=sha(scores),evidence=data['evidence'],parent=base,models={k:sha(p) for k,p in files.items()},views={})
    radius=limits['local']['sigmaSpan']*s.fixture.span
    limit=limits['local']['toleranceSpan']*s.fixture.span
    for k in s.raw['views']:
        m=measurement(s.native,k,s.raw,normals=True)
        step=round(.5*radius*m.camera.scale)
        images={}
        for label,(v,t) in meshes.items():
            ref=data['views'][k] if label==variant else s.report(label,k)
            hit,_,z=m.render(v,t)
            z[hit<0]=np.nan
            assert digest(z)==ref['renderedDigest']
            images[label]=z
        axes={}
        for axis,key in [(1,'horizontal'),(0,'vertical')]:
            selected,counts=mask(m,step,axis,limit)
            assert counts['flatBoth']>0
            stats={}
            for label,z in images.items():
                values,passed=measure(z,selected,step,axis,limit)
                if label==base:
                    prior=passed.copy()
                values['lost']=int((prior&~passed).sum())
                values['gained']=int((passed&~prior).sum())
                assert values['agreeing']==int(prior.sum())+values['gained']-values['lost']
                stats[label]=values
            print(n,kind,k,key,counts['flatBoth'],np.round([100*a['within'] for a in stats.values()],4),flush=True)
            axes[key]=dict(**counts,step=step,byModel=stats)
        output['views'][k]=axes
    save(HERE/n/variant/(kind+'-lines.json'),output)


if __name__=='__main__':
    import sys
    for arg in sys.argv[1:]:
        compare(*arg.split('/'))
