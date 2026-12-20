"""Apply the earlier signed depth edits to the optional joint fit after eye clearance."""
from dataclasses import replace
import sys
from unittest.mock import patch
from common import HERE,CACHE,read,sha,np,save
from clay import balance,registration
from clay.verify import Rig
from depth.rays import digest
from turnaround import fields
from intervention import intervention
from render import Source
from response import changes,measure
from strip_response import FRONTS,SIGNS,intent,strip,response
from strip_finish import cleared,depths,certify
from continue_control import check
import mutual_fit

PROGRAM=HERE/'mutual_response.py'


def run_fit(s,parent,out):
    limits=read(HERE/'tolerances.json')['limits']
    fit=balance.fit(s.path,s.cal,s.native,parent,out,limits,joint=True)
    assert fit['parent']==sha(parent) and fit['sha256']==sha(out)
    assert fit['after']['clear'] and fit['safety']['ok'] and fit['joint'] and not fit['published']
    assert fit['steps'][0]['initial']==digest(Rig(parent).parts['Skin'][0])
    check(fit['steps'][0]['steps'])
    motion=certify(out)
    assert motion['passed'] and motion['glb']==sha(out)
    print('Verified',out.relative_to(CACHE),sha(out),'gain',fit['trials'][-1]['gain'],flush=True)
    return dict(checked=fit,sweep=motion)


def forehead(s,base,before):
    name,kind=s.name,s.target
    folder=HERE/name/'intervention'
    source=folder/(kind+'-extra.json')
    verified=read(source)
    values,diag,panels,reg=intervention(s.path,s.cal)
    assert diag==verified['perturbations'] and s.reg==reg
    assert sha(s.cal/'cameras.json')==verified['calibration']
    assert sha(s.native/'registration.json')==verified['native']
    old=verified['versions']['checked']
    root=CACHE/name/'edits'/kind
    parent=root/'checked/clay.glb'
    out=root/'mutual/clay.glb'
    assert old['edited']==sha(parent) and old['base']==base['parent']
    print(name,kind,'forehead from',sha(parent),flush=True)
    with changes(s,values):
        run=run_fit(s,parent,out)
    result=measure(s,values,panels,before,out)
    assert sha(s.native/'registration.json')==verified['native']
    record=dict(design=base['design'],program=sha(PROGRAM),source=sha(source),
                edit=verified['perturbations'],measurement=result,**run)
    save(folder/(kind+'-mutual.json'),record)


def bridge(s,base,before):
    assert s.target=='saved'
    folder=HERE/s.name/'section-response'
    source=folder/'ten-checked.json'
    old=read(source)
    packed,native,desired=intent(s)
    original=read(folder/'inputs.json')
    for k,item in desired.items():
        if k in ('x','y','intendedMm'):
            np.testing.assert_array_equal(original[k],item)
        elif k=='inputs':
            for key,stats in item.items():
                for variant,block in stats.items():
                    assert block['digest']==original[k][key][variant]['digest']
        else:
            assert original[k]==item
    assert old['base']==base['parent']
    record=dict(design=base['design'],program=sha(PROGRAM),source=sha(source),
                inputs=sha(folder/'inputs.json'),base=sha(before))
    responses={}
    load=registration.load
    measure_grid=fields.measurement
    for label,sign in SIGNS.items():
        def observed(*args,**kwargs):
            v,p,pts,panels,reg=load(*args,**kwargs)
            assert reg==s.reg
            for key in FRONTS:
                panels[key].depth=panels[key].depth+sign*packed[key]
            return v,p,pts,panels,reg
        def image(path,key,*args,**kwargs):
            assert path==s.native
            view=measure_grid(path,key,*args,**kwargs)
            return replace(view,z=view.z+sign*native[key]) if key in FRONTS else view
        parent=cleared(s,'ten',label)
        assert old[label]['fit']['sha256']==sha(parent)
        out=parent.parent.parent/'mutual/clay.glb'
        print(s.name,'bridge',label,'from',sha(parent),flush=True)
        with (patch.object(registration,'load',observed),patch.object(fields,'measurement',image),
              patch.object(balance,'measurement',image)):
            record[label]=run_fit(s,parent,out)
        responses[label]=strip(depths(*Rig(out).parts['Skin']))
    record['effect']=response(responses['minus'],strip(depths(*Rig(before).parts['Skin'])),
                              responses['plus'],np.asarray(original['intendedMm']))
    print(s.name,'checked gain',old['effect']['gain'],'joint gain',record['effect']['gain'],flush=True)
    assert sha(s.native/'registration.json')==original['evidence']
    save(folder/'mutual.json',record)


if __name__=='__main__':
    for job in sys.argv[1:]:
        name,kind,role=job.split('/')
        reference=read(HERE/name/'mutual'/(kind+'.json'))
        file=mutual_fit.path(name,kind)
        assert reference['design']==mutual_fit.design() and reference['glb']==sha(file)
        dict(bridge=bridge,forehead=forehead)[role](Source(name,kind),reference,file)
