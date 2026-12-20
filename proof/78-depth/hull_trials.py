"""Orla development runs for broad displacement. No fitting of a camera or image.

0 all exterior samples, 1 individually inconsistent (graded) plus restraint,
2 all plus restraint, 3 paired, 4 paired plus restraint, 5 full range system,
6 as 5 following the earlier coverage experiment, 7 alternate spatial prior
with graded evidence, 8 as 7 with native votes. Use only 6 on other inputs.
"""
from functools import cached_property
from scipy import sparse
from scipy.integrate import quad
from scipy.optimize import brentq
from common import HERE,CACHE,save,read,sha,np
from clay import balance,registration,depth_fit,score
from clay.fit import safety
from clay.bundle import weights
from clay.verify import Rig
from sculpt import finish
from depth import silhouette,retention,relative,fusion,chords
from depth.rays import face_geometry,interior,digest
from depth.evaluate import residual,relief
from turnaround.fields import measurement
from turnaround.support import Support
from base import ramp
from render import Source
from compare import check_export
from trace import surface,profile
from profiles import profile_rows
import hull_fit,reserve_fit


def half():
    """Half correlation for the ideal planar screen with noise at all frequencies.

    Integrating the orthogonal wave number out of (1+u²+v²)^-2 leaves
    a multiple of (1+u²)^-1.5. Its integral on 0..infinity is one.
    """
    def correlation(r):
        return quad(lambda u:(1.+u*u)**-1.5,0,np.inf,weight='cos',wvar=r)[0]
    return brentq(lambda x:correlation(x)-.5,.1,10.)


class Pilot:
    def __init__(self):
        s = self.s = Source('orla','saved')
        self.original = check_export(s.name,'ten-checked')
        raw,_,_,self.panels,reg = registration.load(s.path,s.cal)
        _,span,_,body,_,_,_ = finish.inputs(self.original,s.cal)
        self.span = span
        self.limits = read(HERE/'tolerances.json')['limits']
        bands = tuple((r,t) for _,r,t in score.band_spec(self.limits,span))
        self.radius = max(r for r,_ in bands)
        self.width = self.limits['depth']['toleranceSpan']*span
        self.length = hull_fit.verify()['lengthSpan']*span
        self.pr = relative.Precision(self.width,bands,slopes=depth_fit.Recipe().slopes*span)
        self.views = depth_fit.observations(raw,self.panels,reg,10,depth_fit.Recipe(),None,s.native)
        self.outlines = hull_fit.masks(s)
        self.faces = s.fixture.cut
        self.body = body
        b,t,a,m,d,_ = balance.basis(body,s.fixture.skin,span,depth_fit.Recipe())
        self.base,self.tri,self.active,self.maps,self.stencil = b,t,a,m,d[:,a]
        self.half = half()
        self.select(self.original)

    def select(self,file):
        rig = Rig(file)
        self.vertex,self.skin = rig.parts['Skin']
        self.eyes = rig.parts['Eyes']
        n,area = face_geometry(self.vertex,self.faces)
        self.normal = n
        self.mass = np.bincount(self.faces.ravel(),np.repeat(area/3.,3),minlength=len(self.vertex))
        self.conf = {k:weights(self.vertex,self.panels[k].confidence,self.span)
                     *ramp(-2.17,-1.65,self.vertex[:,1]/self.span) for k in self.outlines}

    @cached_property
    def support(self):
        folder = CACHE/self.s.name/'adapter'/self.s.target/'support'
        evidence = Support(folder,read(folder/'index.json'))
        evidence.verify(self.s.raw,self.s.native,self.limits,self.span,10)
        return evidence

    def exterior(self,v,trial):
        errors = {k:m.exterior(v) for k,m in self.outlines.items()}
        opposed = {a:b for i,j in silhouette.pairs(self.outlines) for a,b in ((i,j),(j,i))}
        for k,(distance,g) in errors.items():
            ratio = self.width/1.96*self.outlines[k].camera.scale/np.sqrt(2.)
            w = self.mass*self.conf[k]*ratio**2
            test = np.minimum(distance,errors[opposed[k]][0]) if trial>=3 else distance
            keep = (test>(0 if trial in (0,2) else self.width))&(w>0)
            if not np.any(keep):
                continue
            if trial in (1,7,8):
                w[keep] *= 1.-(self.width/test[keep])**2
            yield np.flatnonzero(keep),g[keep],distance[keep],w[keep]

    def solve(self,trial):
        v = self.vertex
        length = self.length/self.half if trial>=7 else self.length
        L,_ = retention.operator(self.base,self.tri,length)
        prior = sparse.block_diag([L[self.active][:,self.active]]*3,format='csc')
        def surface_at(x):
            return v+self.stencil@x.reshape(3,-1).T
        def objective(x):
            return x@(prior@x)+sum(w@d**2 for _,_,d,w in self.exterior(surface_at(x),trial))

        def outlines(p):
            for ids,g,d,w in self.exterior(p,trial):
                block = sparse.hstack([self.stencil[ids].multiply(a[:,None]) for a in g.T],format='csr')
                yield block,d,w

        pr = self.pr
        views = self.views
        if trial==8:
            views,pr = balance.weighted(views,pr,self.support)
        def terms(p):
            yield from outlines(p)
            if trial in (0,3):
                return
            planes = fusion.plane_rows(self.maps,self.faces,self.normal)
            op = chords.retention if trial<5 else retention.reserve
            for o in self.views:
                yield from op(o,v,v,self.faces,planes,self.normal,pr,occluder=self.eyes)

        if trial>=5:
            x,_ = relative.increment(v,self.faces,views,self.maps,pr,prior=prior,
                                     constraints=terms(v),occluder=self.eyes)
            return surface_at(x)
        x = np.zeros(prior.shape[0])
        for _ in range(6 if trial==0 else 1):
            A,b = prior,-(prior@x)
            for J,d,w in terms(surface_at(x)):
                W = J.multiply(w[:,None]).T
                A = A+W@J
                b += W@d
            u = sparse.linalg.spsolve(A.tocsc(),b,permc_spec='MMD_AT_PLUS_A')
            if trial!=0:
                x += u
                break
            _,gain = min((objective(x+f*u),f) for f in (1.,.5,.25,.125,0.))
            if gain==0.:
                break
            x += gain*u
        return surface_at(x)

    def check(self,trial):
        if trial==6:
            self.select(reserve_fit.path(self.s.name,self.s.target))
        proposal = self.solve(trial)
        v,history = retention.retain(self.vertex,proposal,self.faces,
               lambda:(measurement(self.s.native,k,self.s.raw) for k in self.s.views),
               self.radius,store=finish.storage)
        assert not any(history[-1]['lost'].values())
        if trial==6:
            file = hull_fit.path(self.s.name,self.s.target)
            np.testing.assert_array_equal(Rig(file).parts['Skin'][0],v)
        report = dict(positions=digest(v),history=history,safety=safety(self.vertex,v,self.skin),
                      section=profile(surface(v,self.skin)),views={})
        geom = score.combined([(v,self.faces),self.eyes])
        for k in (*self.s.main,'front'):
            o = measurement(self.s.native,k,self.s.raw)
            prior = self.s.report('ten-checked',k)
            h,_,z = o.render(*geom)
            e = residual(o,h,z)
            def change(name,field,t):
                return 100*((abs(field)<=t).sum()/o.valid.sum()-prior[name]['within'])
            row = report['views'][k] = dict(depth=change('depth',e,self.width),
                     **{key:change(key,relief(e,o.valid,r*o.camera.scale),t)
                     for key,r,t in score.band_spec(self.limits,self.span)})
            if k in ('left','right'):
                p = profile_rows(o.camera,self.outlines[k].interior,interior(h>=0),
                                 self.span,self.s.fixture.points)
                row.update(line19=p['line19']['forwardMm'],tip=p['sections']['tip']['covered']['signedMedian'])
        print(trial,'width',report['section'][2],'changes',*[round(r['depth'],4)
             for r in report['views'].values()],'sides',*[round(report['views'][k]['line19'],3)
             for k in ('left','right')],flush=True)
        return report


if __name__=='__main__':
    pilot = Pilot()
    results = dict(original=sha(pilot.original),policy=sha(hull_fit.SEAL),half=pilot.half,models={})
    for trial in range(9):
        results['models'][trial] = pilot.check(trial)
        save(HERE/'orla/hull-trials.json',results)
