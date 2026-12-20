"""Conditional influence and change after removing lateral forces on slopes."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from common import np,HERE,CACHE,read,sha,save
from depth import occlusion,fusion
from depth.rays import face_geometry
from scipy import sparse
from scipy.sparse.linalg import splu
from clay import depth_fit
from experiment import FREEZE,verify
from leverage import samples,readout,summary
from render import Source
from compare import check_export
import crossings
import sys


class Audit:
    def __init__(self,src,exclude=False):
        self.exclude=exclude
        self.labels=samples(src)
        self.log=[]
        self.solver=fusion.spsolve
        self.operation=fusion.increment
        self.rule=occlusion.constraints
        self.detect=occlusion.transitions
        self.scale=depth_fit.Recipe().step

    def increment(self,v,t,views,maps,settings,**kw):
        self.vertices=v
        self.faces=t
        self.adjacent=crossings.neighbors(t)
        self.maps=maps
        self.stats={}
        self.blocks=[]
        with patch.object(fusion,'spsolve',self.solve),patch.object(occlusion,'constraints',self.scan):
            return self.operation(v,t,views,maps,settings,**kw)

    def scan(self,v,t,view,maps,width,mass,buffer=None,occluder=None):
        assert v is self.vertices and t is self.faces
        projected=view.camera.project(v)
        def detect(o,h,d,limit):
            for pair in self.detect(o,h,d,limit):
                y,x,axis,sign,delta,quality=pair
                q=x+sign*(axis==0)
                p=y+sign*(axis==1)
                cls,walk,last=crossings.classify(projected,t,self.adjacent,h,y,x,axis,sign)
                self.pair=dict(x=x,y=y,x2=q,y2=p,delta=delta,quality=quality,kind=cls,edges=walk,
                    near=h[y,x],far=h[p,q],last=last,z0=d[y,x],z1=d[p,q],
                    ref0=o.z[y,x],ref1=o.z[p,q])
                yield pair
        counts=self.stats[view.name]=Counter()
        with patch.object(occlusion,'transitions',detect):
            for M,b,w in self.rule(v,t,view,maps,width,mass,buffer,occluder):
                cls=self.pair['kind']
                assert M.shape[0]==len(cls)
                for label in np.unique(cls):
                    active=(cls==label)&(w>0.)
                    counts[str(label)]+=int(active.sum())
                    if not active.any() or self.exclude:
                        continue
                    data={k:v[active] for k,v in self.pair.items()}
                    self.blocks.append((view.name,str(label),M[active],b[active],w[active],data,view.camera))
                # Zeroing the row weight is equivalent to removing the row
                # from both sides without moving or editing a source pixel.
                yield M,b,(w*(cls!='continuous') if self.exclude else w)

    def solve(self,A,b):
        x=self.solver(A,b)
        record=dict(order=len(self.log),active={k:dict(r) for k,r in self.stats.items()})
        self.log.append(record)
        counts=Counter()
        for row in self.stats.values():
            counts.update(row)
        print('Update',record['order'],'positive lateral rows',dict(counts),flush=True)
        if self.exclude or not self.blocks:
            return x
        v,t=self.vertices,self.faces
        n=face_geometry(v,t)[0]
        P=fusion.plane_rows(self.maps,t,n)
        before=readout(v,t,self.labels,P,n)
        J=np.vstack([row['J'] for row in before.values()])
        Y=splu(A).solve(J.T,trans='T')*self.scale
        forces={}
        high={}
        lhs,rhs=A,b
        for key,label,M,d,w,data,cam in self.blocks:
            name=key+'/'+label
            W=M.multiply(w[:,None]).tocsr()
            individual=(W@Y)*d[:,None]
            forces[name]=forces.get(name,0.)+individual.sum(0)
            if label!='continuous':
                continue
            lhs=lhs-W.T@M
            rhs=rhs-W.T@d
            for i,probe in enumerate(self.labels):
                for metric in ('centre','height'):
                    contribution=summary(individual[:,5*i:5*i+5].T)[metric]
                    j=int(abs(contribution).argmax())
                    selected=probe+'/'+metric
                    if abs(contribution[j])>abs(high.get(selected,{}).get('mm',0.)):
                        high[selected]=dict(key=key,metric=metric,mm=contribution[j],cam=cam,
                              weight=w[j],target=d[j],**{k:r[j] for k,r in data.items()})
        trial=self.solver(lhs.tocsc(),rhs)
        changed=J@(trial-x)*self.scale
        record['sites']={}
        for i,k in enumerate(self.labels):
            sl=slice(5*i,5*i+5)
            loads={term:d[sl] for term,d in forces.items()}
            continuous=sum((d for term,d in loads.items() if term.endswith('/continuous')),np.zeros(5))
            record['sites'][k]=dict(current=before[k]['z'],proposal=J[sl]@x*self.scale,
                loads=loads,removed=continuous,difference=changed[sl])
            print(k,'conditional force',round(float(summary(continuous)['height']),5),
                  'one-step height change',round(float(summary(changed[sl])['height']),5),flush=True)
        record['examples']={}
        for k,r in high.items():
            cam=r.pop('cam')
            if k.endswith('/height'):
                path=CACHE/'segments'/(self.tag+'-'+str(record['order'])+'-'+k.split('/')[0]+'.npz')
                path.parent.mkdir(parents=True,exist_ok=True)
                np.savez(path,v=cam.project(v).astype('f'),t=t)
                r.update(archive=path.name,hash=sha(path))
            record['examples'][k]=r
        return x

    def run(self,s,target):
        self.tag=s.name+'-'+s.target
        with patch.object(fusion,'increment',self.increment):
            return depth_fit.fit(s.path,s.cal,target,count=10,native=s.native)


def audit(person,kind):
    s=Source(person,kind)
    checker=Audit(s)
    with TemporaryDirectory(dir=CACHE) as folder:
        path=Path(folder)/'clay.glb'
        fit=checker.run(s,path)
        method='ten' if kind=='saved' else 'direct'
        assert fit['sha256']==sha(path)==sha(check_export(person,method))
        report=dict(design=sha(FREEZE),protocol=sha(HERE/'crossings-protocol.md'),
            walk=sha(HERE/'crossings.py'),code=sha(HERE/'crossing_terms.py'),measure=sha(HERE/'leverage.py'),
            unchangedExport=sha(path),steps=checker.log)
        saved=HERE/person/(kind+'-leverage.json')
        if saved.exists():
            trace=read(saved)
            assert trace['program']==sha(HERE/'leverage.py') and trace['unchangedExport']==sha(path)
            for x,y in zip(checker.log,trace['steps'],strict=True):
                for site,item in x.get('sites',{}).items():
                    ref=y['sites'][site]
                    np.testing.assert_allclose(ref['proposal'],item['proposal'],atol=1.e-10)
                    term=sum((np.asarray(z) for k,z in ref['loads'].items() if k.startswith('jump/')),np.zeros(5))
                    np.testing.assert_allclose(sum(item['loads'].values()),term,atol=1.e-10)
            report['matchedLoads']=sha(saved)
        save(HERE/person/(kind+'-crossings.json'),report)
        print(person,kind,'same GLB',sha(path),flush=True)


if __name__=='__main__':
    verify()
    for arg in sys.argv[1:]:
        audit(*arg.split('/'))
