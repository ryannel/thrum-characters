"""Isolate damping of the signed pulse during initial frontal registration."""
from dataclasses import replace
from unittest.mock import patch
import sys
from common import HERE,read,sha,np,save
from strip_response import FRONTS,ROWS,pulse,strip,delta
from depth import fusion
from clay import registration,depth_fit
from clay.rig import Surface
from trace import GRID,X
from failure import depths
from render import Source
from experiment import verify,FREEZE

CASES = ('ordinary','fixed','soft','noNormals','noBending','neither','flat','basis')
XCOL = X[abs(X)<21]


def measure(step,want):
    def gain(x):
        return float(step[x]@want[x]/(want[x]@want[x]))
    return dict(negativeX=gain(XCOL<0),positiveX=gain(XCOL>0),all=gain(slice(None)),
                rms=float(np.mean((step-want)**2)**.5),columnMm=step)


def influence(e,d,width):
    """Secant slope of residual / (1 + (residual / width)^2)."""
    r,q = e/width,d/width
    return (1.-r*r+q*q)/((1.+(r+q)**2)*(1.+(r-q)**2))


def patches(mesh,views,width,span):
    v,t = mesh
    out = {}
    for o in views:
        h,_,z = o.render(v,t)
        ok = (h>=0)&o.valid
        r = (o.z-z).astype(float)
        d = pulse(o,span)
        x,y = np.meshgrid((np.arange(o.z.shape[1])-o.camera.offset[0])/o.camera.scale,
                        (o.camera.offset[1]-np.arange(o.z.shape[0]))/o.camera.scale)
        for label,centre in [('negativeX',-10.5),('positiveX',10.5)]:
            use = ok&(abs(y+19)<1.)&(abs(x-centre)<1.5)
            assert use.any()
            a,b = r[use],d[use]
            assert (b>0).all()
            s = influence(a,b,width)
            def value(t):
                return t/(1.+(t/width)**2)
            np.testing.assert_allclose(s,(value(a+b)-value(a-b))/(2*b),rtol=1.e-6,atol=1.e-7)
            out.setdefault(label,{})[o.name] = dict(pixels=int(use.sum()),deltaMm=float(np.median(b)),
                residualMm=float(np.median(a)),secant=float(np.median(s)),
                nonpositive=int(np.count_nonzero(s<=0.)),w=float(np.median(1./(1.+(a/width)**2))))
    return out


def run(n):
    s = Source(n,'saved')
    raw,_,_,panels,reg = registration.load(s.path,s.cal)
    span = reg['span']
    params = depth_fit.Recipe()
    ref = HERE/n/'section-response'
    inputs = read(ref/'inputs.json')
    want = delta(GRID[:,:,0],GRID[:,:,1],span)[ROWS].mean(0)
    np.testing.assert_array_equal(want,inputs['intendedMm'])
    assert inputs['evidence']==sha(s.native/'registration.json')
    assert inputs['calibration']==sha(s.cal/'cameras.json')
    before = Surface(raw)
    v = before.smooth(raw)
    t = registration.head_triangles(v,before.tri,span)
    views = [o for o in depth_fit.observations(raw,panels,reg,10,params,native=s.native)
             if o.name in FRONTS]
    assert len(views)==2
    step = {o.name:pulse(o,span) for o in views}
    width = params.rejection*span
    doc = dict(design=sha(FREEZE),program=sha(HERE/'sensitivity.py'),reference=sha(ref/'inputs.json'),
        baseline=sha(ref/'ten.json'),widthMm=width,x=XCOL,patch=patches((v,t),views,width,span),cases={})
    # Preserve the actual packed-domain roundoff used by the signed control.
    fields = {}
    for k in FRONTS:
        rec = reg['views'][k]
        o = panels[k]
        d = step[k]/rec['calibration']['scale']
        fields[k] = {}
        for sign in (-1,0,1):
            with patch.object(o,'depth',o.depth+sign*d):
                fields[k][sign] = registration.metric_view(k,o,rec).z
    basic = fusion.increment
    frozen = []
    def solve(label,sign,store=False):
        config = params
        obs = [replace(o,z=fields[o.name][sign]) for o in views]
        if label in ('noNormals','neither'):
            config = replace(config,slopes=0.)
        if label in ('noBending','neither'):
            config = replace(config,bending=0.)
        if label=='soft':
            config = replace(config,power=.5)
        iterates = []
        def record(surface,tri,observations,maps,settings,**kw):
            number = len(iterates)
            if store:
                coeff = {}
                for o in observations:
                    hit,_,z = o.render(surface,tri)
                    good = (hit>=0)&o.valid
                    residual = o.z[good].astype(float)-z[good]
                    coeff[o.name] = np.zeros(o.z.shape)
                    coeff[o.name][good] = 1./(1.+(residual/width)**2)
                frozen.append(coeff)
            if label=='fixed':
                observations = [replace(o,range_confidence=frozen[number][o.name]) for o in observations]
                settings = replace(settings,width=np.inf)
            if label=='flat':
                settings = replace(settings,width=np.inf)
            x,stats = basic(surface,tri,observations,maps,settings,**kw)
            d = fusion.apply(maps,x)
            if label=='basis' and not number:
                # Best linear projection of the requested depth change.
                # No actual anatomical update is made in this diagnostic.
                def clean(o):
                    _,_,z = o.render(surface,tri)
                    return replace(o,z=z+sign*step[o.name],normal=None,range_confidence=None)
                u,_ = basic(surface,tri,[clean(o) for o in observations],maps)
                d = fusion.apply(maps,u)
            a = depths(surface,tri)
            b = depths(surface+d,tri)
            iterates.append(dict(initial=strip(a)['depth'],proposal=strip(b)['depth']))
            return x,stats
        with patch.object(fusion,'increment',record):
            body,log = depth_fit.register_landmarks(raw,obs,span,config)
        assert np.array_equal(body[:,:2],raw[:,:2]) and len(log)==len(iterates)==3
        final = strip(depths(before.smooth(body),before.tri))
        if label=='ordinary' and sign:
            recorded = read(ref/'ten.json')['plus' if sign==1 else 'minus']['trace']['landmark ranges']
            np.testing.assert_allclose(final['depth'],recorded['depth'],atol=1.e-6,rtol=0.)
        if label=='basis':
            return [iterates[0]['proposal']]
        return [iterates[0]['proposal'],iterates[1]['initial'],iterates[2]['initial'],final['depth']]

    unmodified = solve('ordinary',0,True)
    repeated = solve('fixed',0)
    assert len(frozen)==3
    doc['unperturbedMaxDifferenceMm'] = float(abs(np.array(repeated)-unmodified).max())
    for method in CASES:
        minus = solve(method,-1)
        plus = solve(method,1)
        records = {k:measure(.5*(p-m),want) for k,m,p in zip(
            ('proposal','first','second','third')[:len(minus)],minus,plus,strict=True)}
        doc['cases'][method] = records
        a = list(records.values())[-1]
        print(n,method,'gain',*[round(a[k],4) for k in ('negativeX','positiveX','all')],flush=True)

    for k,c in doc['patch'].items():
        print(n,k,*[(key,round(val['residualMm'],2),round(val['secant'],3)) for key,val in c.items()])
    print('Fixed and ordinary first trajectory differ by',doc['unperturbedMaxDifferenceMm'],'mm',flush=True)
    save(ref/'sensitivity.json',doc)


if __name__=='__main__':
    verify()
    for person in sys.argv[1:]:
        run(person)
