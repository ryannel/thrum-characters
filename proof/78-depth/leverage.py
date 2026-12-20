"""Separate the forces in each actual sparse update at *fixed* detector pixels.

A block's contribution means (projection derivative) A^-1 b_block for
the observed IRLS matrix A. Only the loads are additive. This is not a
claim that deleting a term would leave visibility or stiffness unchanged.
"""
from common import HERE,CACHE,read,sha,np,save
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
from collections import defaultdict
from tempfile import TemporaryDirectory
from scipy import sparse
from scipy.sparse.linalg import splu
from clay import depth_fit, strain, registration
from clay.rig import Surface
from clay.verify import Rig
from depth import fusion
from turnaround.fields import measurement
from render import Source
from compare import check_export
from experiment import FREEZE,verify
import sys


def samples(s):
    locations={}
    for key in ('front','atlasFront'):
        if key not in s.raw['views']:
            continue
        camera=s.camera(key)
        XYZ=np.column_stack([np.linspace(-21.,21.,5),np.full(5,-19.),np.zeros(5)])
        locations[key]=np.rint(camera.project(XYZ)[:,:2]).astype(int)
    # This case was located by visual inspection in the first export.
    # It is a readout only and never enters a solver equation.
    if s.name=='orla' and s.target=='saved':
        witness=read(HERE/'orla/ridge.json')
        assert witness['evidence']==sha(s.native/'registration.json')
        locations['temple']=np.c_[witness['columns'],np.full(5,witness['y'])]
    return {k:(measurement(s.native,'right' if k=='temple' else k,s.raw),q)
            for k,q in locations.items()}


def readout(v,t,sites,planes=None,n=None):
    rows=[]
    for view,xy in sites.values():
        x,y=xy.T
        h,b,z=view.render(v,t)
        at=h[y,x]
        assert view.valid[y,x].all() and (at>=0).all()
        row=dict(z=z[y,x].astype(float),hit=at)
        if planes is not None:
            bar=b[y,x].astype(float)
            cos=n[at]@view.camera.R[2]
            coeff=np.c_[1.-bar.sum(1),bar]/cos[:,None]
            mat=sparse.csr_matrix((coeff.ravel(),(at[:,None]*3+np.arange(3)).ravel(),
                np.arange(0,3*len(x)+1,3)),shape=(len(x),3*len(t)))
            row.update(incidence=cos,J=(mat@planes).toarray())
        rows.append(row)
        del h,b,z
    return dict(zip(sites,rows,strict=True))


def summary(z):
    return {'centre':z[2],'height':z[2]-.5*(z[0]+z[-1]),
            'flanks':.5*(z[1]+z[3])-.25*(z[0]+z[-1])-.5*z[2]}


def allocate(s,record):
    sites=samples(s)
    output=record['probes']={}
    for k,(view,xy) in sites.items():
        obs=view.z[tuple(xy.T[::-1])].astype(float)
        output[k]=dict(xy=xy,source=obs,metrics=summary(obs))
    refine,limit=depth_fit.refine,strain.limit
    increment,solve=fusion.increment,fusion.spsolve
    moments,planes,rims=fusion.moments,fusion.plane_rows,depth_fit.rim_rows
    steps=record['steps']=[]
    source={}
    state={}

    def observe(cage,q,stencil,t,lock,panels,views,span,recipe,fine=False,along=None,occluder=None):
        stage='registration' if along is not None else 'fine' if fine else 'cage'
        source.update(stage=stage,S=stencil,step=recipe.step)
        with patch.object(fusion,'increment',update),patch.object(strain,'limit',guard):
            return refine(cage,q,stencil,t,lock,panels,views,span,recipe,fine=fine,along=along,occluder=occluder)

    def update(v,t,views,maps,settings,**kw):
        state.clear()
        state.update(v=v,t=t,load={'prior':kw['pull']})
        with patch.object(fusion,'spsolve',system),patch.object(fusion,'plane_rows',linear),patch.object(fusion,'moments',rhs):
            return increment(v,t,views,maps,settings,**kw)

    def linear(maps,t,n):
        P=state['P']=planes(maps,t,n)
        state['before']=readout(state['v'],t,sites,P,n)
        return P

    def rhs(v,t,n,view,settings,occluder=None):
        h,b,d=moments(v,t,n,view,settings,occluder)
        depth=moments(v,t,n,view,replace(settings,slopes=0.),occluder)[1]
        for kind,values in [('depth',depth),('normal',b-depth)]:
            state['load'][kind+'/'+view.name]=state['P'].T@values.ravel()
        return h,b,d

    def constraints(v,t,panels,maps,span,recipe,blur,packed,log,occluder):
        seen=set()
        for row in rims(v,t,panels,maps,span,recipe,blur,packed,log,occluder):
            k=next(reversed(log))
            key=('jump/' if k in seen else 'outline/')+k
            M,goal,w=row
            b=M.multiply(np.asarray(w)[:,None]).T@goal
            state['load'][key]=state['load'].get(key,0.)+b
            seen.add(k)
            yield row
        assert seen==set(log)

    def system(matrix,b):
        x=solve(matrix,b)
        err=float(np.max(abs(b-sum(state['load'].values()))))
        assert err<1.e-10*max(1.,abs(b).max()),err
        J=np.vstack([row.pop('J') for row in state['before'].values()])
        # Solve the transposed system so every camera gets the exact same
        # conditional inverse, including the actual damping and constraints.
        Y=splu(matrix).solve(J.T,trans='T')
        part={k:(Y.T@v)*source['step'] for k,v in state['load'].items()}
        predicted=(J@x)*source['step']
        diff=np.max(abs(predicted-sum(part.values())))
        assert diff<1.e-8,diff
        state.update(part=part,predicted=predicted,diff=diff,loadError=err)
        return x

    def guard(v,tri,move,locked=None,bound=.65):
        actual,log=limit(v,tri,move,locked,bound)
        after=readout(source['S']@(v+actual),state['t'],sites)
        unguarded=readout(source['S']@(v+move),state['t'],sites)
        item=dict(stage=source['stage'],order=len(steps),strain=log,loadError=state['loadError'],
                  reconstructionMm=state['diff'],sites={})
        for i,k in enumerate(sites):
            sl=slice(5*i,5*i+5)
            before=state['before'][k]
            parts={label:v[sl] for label,v in state['part'].items()}
            pred=state['predicted'][sl]
            applied=after[k]['z']-before['z']
            trial=unguarded[k]['z']-before['z']
            row=dict(before=before,loads=parts,proposal=pred,nonlinear=trial-pred,
                strainCorrection=applied-trial,after=after[k],unguarded=unguarded[k])
            item['sites'][k]=row
            line=[k,source['stage'],len(steps)]
            for metric in ('centre','height'):
                grouped=defaultdict(float)
                for label,contribution in parts.items():
                    grouped[label.split('/')[0]]+=summary(contribution)[metric]
                line.extend([metric,round(float(summary(before['z'])[metric]),3),'to',round(float(summary(after[k]['z'])[metric]),3),
                    {j:round(float(h),3) for j,h in grouped.items()}])
            print(*line,flush=True)
        steps.append(item)
        return actual,log

    with TemporaryDirectory(dir=CACHE) as tmp:
        target=Path(tmp)/'clay.glb'
        with patch.object(depth_fit,'refine',observe),patch.object(depth_fit,'rim_rows',constraints):
            fit=depth_fit.fit(s.path,s.cal,target,count=10,native=s.native)
        reference=check_export(s.name,'ten' if s.target=='saved' else 'direct')
        assert fit['sha256']==sha(reference)==sha(target)
        record['unchangedExport']=sha(reference)
        record['raw']=readout(*Rig(target).parts['Skin'],sites)
        checked=check_export(s.name,('ten' if s.target=='saved' else 'direct')+'-checked')
        record['checked']=readout(*Rig(checked).parts['Skin'],sites)
        record['checkedFile']=sha(checked)
    print(s.name,s.target,'reconstructed',len(steps),'updates. Largest load error mm',
        max(x['reconstructionMm'] for x in steps),'same GLB',record['unchangedExport'],flush=True)


def run(n,kind):
    s=Source(n,kind)
    record=dict(design=sha(FREEZE),calibration=sha(s.cal/'cameras.json'),native=sha(s.native/'registration.json'),
               program=sha(HERE/'leverage.py'))
    allocate(s,record)
    save(HERE/n/(kind+'-leverage.json'),record)


if __name__=='__main__':
    verify()
    for arg in sys.argv[1:]:
        run(*arg.split('/'))
