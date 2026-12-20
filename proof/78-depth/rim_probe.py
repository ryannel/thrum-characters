"""One-off Orla diagnostic. Check the same five rays before and after restoring hits."""
from common import np,HERE,ROOT,sha,read,save
from depth import retention
from depth.rays import digest
from depth.evaluate import residual,relief
from sculpt.finish import storage
from render import Source
from compare import check_export
from clay import score
from clay.fit import safety
from clay.verify import Rig
from isolated import location
from turnaround.fields import measurement
from retention_probe import samples
from rim_scale import separate
from rim_obstacle import proposal
from trace import surface,profile
import reserve_fit
import sys


def test(cases):
    s=Source('orla','saved')
    mask=s.fixture.cut
    source=check_export(s.name,'ten-checked')
    strain=location(s.name,s.target,'membrane').with_name('checked')/'clay.glb'
    assert sha(strain)==read(HERE/'orla/membrane/saved.json')['checked']['sha256']
    prior=reserve_fit.path(s.name,s.target)
    assert sha(prior)==read(HERE/'orla/reserve/saved.json')['glb']
    ridge=read(HERE/'orla/ridge.json')
    reference=measurement(s.native,'right',s.raw,normals=True)
    s0=Rig(source)
    goal=Rig(strain).parts['Skin'][0]
    spec=read(HERE/'tolerances.json')['limits']
    length=spec['local']['sigmaSpan']*s.fixture.span
    detail=spec['fine']['sigmaSpan']*s.fixture.span
    def views():
        for k in s.raw['views']:
            yield measurement(s.native,k,s.raw)
    def row(v):
        return samples(reference,v,mask,np.array(ridge['columns']),ridge['y'])
    def diagnostic(v,eyes):
        geometry=score.combined([(v,mask),eyes])
        results={}
        for k in (*s.main,'front'):
            o=measurement(s.native,k,s.raw)
            before=s.report('ten-checked',k)
            hit,_,z=o.render(*geometry)
            e=residual(o,hit,z)
            metrics={}
            for key,weights in spec.items():
                tol=weights['toleranceSpan']*s.fixture.span
                r=weights['sigmaSpan']*s.fixture.span
                value=e if not r else relief(e,o.valid,r*o.camera.scale)
                assert tol==before[key]['tolerance']
                metrics[key]=100*(np.sum(abs(value)<=tol)/o.valid.sum()-before[key]['within'])
            results[k]=metrics
        return results

    base=dict(study=sha(HERE/'rim_probe.py'),target=sha(strain),source=sha(source),other=sha(prior),
        band=sha(HERE/'rim_scale.py'),support=sha(HERE/'rim_obstacle.py'),
        camera=sha(s.native/'registration.json'),limits=sha(HERE/'tolerances.json'),
        ridge=sha(HERE/'orla/ridge.json'),baseline=row(s0.parts['Skin'][0]),membrane=row(goal))
    result=HERE/'orla/membrane/restore.json'
    store=read(result) if result.exists() else None
    if store is not None and not all(store[k]==read_value for k,read_value in base.items() if isinstance(read_value,str)):
        raise ValueError('Different pilot definitions')
    base['trials']={} if store is None else store['trials']
    for case in cases:
        mode,restore=case.split('-')
        if mode not in ('local','full','reserve') or restore not in ('lock','normal'):
            raise ValueError(case)
        original=Rig(prior) if mode=='reserve' else s0
        v,t=original.parts['Skin']
        sigma=length*(2 if mode=='full' else 1)
        high,_=separate(v,mask,goal-v,sigma,detail,fixed=~np.any(v!=goal,axis=1))
        obs=dict(start=row(v),sigma=sigma,peak=float(np.linalg.norm(high,axis=1).max()),filtered=row(v+high))
        w=v+high
        print(case,'initial',obs['start']['height'],'filtered',obs['filtered']['height'],flush=True)
        if restore=='normal':
            w,info=proposal(v,w,mask,views,length,store=storage)
            obs.update(obstacle=info,proposed=row(w))
            print(case,'one sided',obs['proposed']['height'],'active',info['active'],'mm unresolved',info['violation'],flush=True)
        out,records=retention.retain(v,w,mask,views,length,store=storage)
        guard=safety(v,out,t)
        obs.update(final=row(out),loss=records,skin=digest(out),safety=guard,section=profile(surface(out,t)),
                   changes=diagnostic(out,original.parts['Eyes']))
        assert not any(records[-1]['lost'].values())
        print(case,'restored',obs['final']['height'],'lost',[sum(x['lost'].values()) for x in records],
              'width',obs['section'][2],'guard',guard,'depth changes',
              [round(float(x['depth']),3) for x in obs['changes'].values()],flush=True)
        base['trials'][case]=obs
        save(result,base)


if __name__=='__main__':
    test(sys.argv[1:] or ['local-lock','local-normal','full-normal','reserve-normal'])
