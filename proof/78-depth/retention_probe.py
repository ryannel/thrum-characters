"""Reproduce the Orla pilots and trace one row before and after restoring rays.

These are isolated proposals, with the original eye inserts for scoring. Only
reserve_fit.py performs the final fit, insert, motion and paired export checks.
"""
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch
from common import HERE,CACHE,save,read,sha,np
from clay import balance,registration,depth_fit,score
from clay.fit import safety
from clay.verify import Rig
from sculpt import finish
from depth import chords,retention,envelope,relative
from depth.rays import face_geometry,digest
from depth.evaluate import residual,relief
from turnaround.fields import measurement
from turnaround.support import Support
from base import unit,normals
from raster import interp
from render import Source
from compare import check_export
from trace import surface,profile
from strength import strength
import chord_fit,reserve_fit


def samples(view,positions,faces,selection,y):
    h,b,z = view.render(positions,faces)
    x = np.arange(selection[0],selection[-1]+1)
    assert np.all(view.valid[y,x] & (h[y,x]>=0))
    n = unit(interp(normals(positions,faces),faces,h[y,x],b[y,x]))@view.camera.R.T
    angle = np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',n,view.normal[y,x]),-1.,1.)))
    observed = z[y,selection].astype(float)
    return dict(height=-chords.height(observed),errors=observed-view.z[y,selection],
                peakNormal=angle.max(),angularMedian=np.median(angle))


def metric_changes(stack,s,limits):
    """Alternate pressure from source-only slope, pixel and normal uncertainty."""
    slope = strength(s.reg,s.raw,limits)['slopes']
    noise = limits['depth']['toleranceSpan']*s.fixture.span/1.96
    ratio = slope['mm']/(depth_fit.Recipe().slopes*s.fixture.span)
    normal_noise = np.sin(np.deg2rad(np.median(slope['angles'])))**2
    keep,outline,increment = chords.retention,envelope.rows,relative.increment

    def angular(view,original,v,t,planes,n,precision,**kw):
        if view.normal is not None:
            h,_,_ = view.render(original,t)
            cosine = np.zeros_like(h,float)
            ok = (h>=0)&view.valid
            normal = face_geometry(original,t)[0]@view.camera.R.T
            cosine[ok] = np.einsum('ij,ij->i',normal[h[ok]],view.normal[ok])
            factor = 1./(1.+(1.-np.clip(cosine,0.,1.)**2)/normal_noise)
            view = replace(view,confidence=factor if view.confidence is None else view.confidence*factor)
        yield from keep(view,original,v,t,planes,n,precision,**kw)

    def rims(view,v,t,maps,area,weights,**kw):
        factor = (noise*view.camera.scale/np.sqrt(2.))**2
        yield from outline(view,v,t,maps,area*factor,weights,**kw)

    def step(v,t,obs,maps,pr,**kw):
        return increment(v,t,obs,maps,replace(pr,slopes=pr.slopes*ratio),**kw)

    for mod,key,fn in [(envelope,'rows',rims),(chords,'retention',angular),(relative,'increment',step)]:
        stack.enter_context(patch.object(mod,key,fn))


def main():
    reserve_fit.verify()
    s = Source('orla','saved')
    label = 'ten-checked'
    source = check_export(s.name,label)
    rig = Rig(source)
    raw,_,_,panels,reg = registration.load(s.path,s.cal)
    _,span,_,body,_,_,_ = finish.inputs(source,s.cal)
    views = depth_fit.observations(raw,panels,reg,10,depth_fit.Recipe(),None,s.native)
    vertex,skin = rig.parts['Skin']
    faces = s.fixture.cut
    limits = read(HERE/'tolerances.json')['limits']
    spec = score.band_spec(limits,span)
    radius = max(r for _,r,_ in spec)
    width = limits['depth']['toleranceSpan']*span
    right = measurement(s.native,'right',s.raw,normals=True)
    ref = read(HERE/'orla/ridge.json')
    assert ref['models'][label]['glb']==sha(source) and ref['right']==right.camera.record()

    def sample(v):
        return samples(right,v,faces,np.asarray(ref['columns']),ref['y'])

    def diagnostics(v):
        geometry = score.combined([(v,faces),rig.parts['Eyes']])
        result = {}
        for k in (*s.main,'front'):
            o = measurement(s.native,k,s.raw)
            prior = s.report(label,k)
            h,_,z = o.render(*geometry)
            e = residual(o,h,z)
            def change(field,delta,t):
                return 100*((abs(delta)<=t).sum()/o.valid.sum()-prior[field]['within'])
            result[k] = dict(depth=change('depth',e,width),**{
                key:change(key,relief(e,o.valid,r*o.camera.scale),tol) for key,r,tol in spec})
        return result

    data = dict(parent=sha(source),design=sha(reserve_fit.SEAL),row=sha(HERE/'orla/ridge.json'),
                baseline=sample(vertex),probes={})
    for trial in ('cage','coupled','guarded','metric','reserve','votes'):
        trace = []
        guard = depth_fit.guarded

        def record(v,t,move):
            out,steps = guard(v,t,move)
            trace.append(sample(out))
            return out,steps

        support = None
        if trial=='votes':
            folder = CACHE/s.name/'adapter'/s.target/'support'
            support = Support(folder,read(folder/'index.json'))
            support.verify(s.raw,s.native,limits,span,10)
        if trial=='cage':
            proposal = Rig(chord_fit.path(s.name,s.target,'cage')).parts['Skin'][0]
        else:
            with ExitStack() as stack:
                stack.enter_context(patch.object(depth_fit,'guarded',record))
                if trial=='coupled':
                    stack.enter_context(patch.object(chords,'retention',lambda *a,**kw:()))
                if trial=='metric':
                    metric_changes(stack,s,limits)
                if trial in ('reserve','votes'):
                    stack.enter_context(patch.object(chords,'constraints',retention.constraints))
                proposal,_ = balance.proposal(body,vertex,skin,rig.parts['Eyes'],faces,panels,
                                              views,span,limits,support,directional=True)
        corrected,history = retention.retain(vertex,proposal,faces,
            lambda:(measurement(s.native,k,s.raw) for k in s.views),radius,store=finish.storage)
        assert not any(history[-1]['lost'].values())
        row = dict(steps=trace,proposed=sample(proposal),restored=sample(corrected),history=history,
                   safety=safety(vertex,corrected,skin),widths=profile(surface(corrected,skin)),
                   skin=digest(corrected),changes=diagnostics(corrected))
        if trial in ('coupled','guarded'):
            file = chord_fit.path(s.name,s.target,trial)
            row['tapered'] = sample(Rig(file).parts['Skin'][0])
            assert sha(file)==ref['models'][trial]['glb']
        if trial=='reserve':
            file = reserve_fit.path(s.name,s.target)
            assert sha(file)==read(HERE/'orla/reserve/saved.json')['glb']
            row['export'] = sample(Rig(file).parts['Skin'][0])
            assert np.array_equal(Rig(file).parts['Skin'][0],corrected)
        data['probes'][trial] = row
        save(HERE/'orla/retention.json',data)
        print(trial,'step heights',*[round(r['height'],3) for r in trace],
              'restored',round(row['restored']['height'],3),'lost per step',
              [sum(h['lost'].values()) for h in history],flush=True)
        print('Section',row['widths'][2],'changes pp',row['changes'],flush=True)


if __name__=='__main__':
    main()
