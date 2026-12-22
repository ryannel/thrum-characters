"""Audit what can change on a closed body when a sole image arrives.

The number of locks is an ablation on the same closed geometry. It does
not change which images were used to construct that starting point.
"""
from dataclasses import replace
import numpy as np
from h3_closure import (HOME,HERE,read,read_mesh,read_build,read_photo,digest,
                        Cache,encode,key,atomic,Camera,Surface,checks,fit,LIMIT,surface)
from h3_check_regions import windows,samples,face_geometry
from h3_lens_review import Lens
from h3_sole import adjust,added,evaluate,feet_only
from h3_occluded import witness,coasts
from h3_ground import Portrait
from h3_intersections import detect,sources
from h3_palm import Sensor,ease,unit
from h3_sequence import angle
from h3_hold import common


def cameras(source,lens,k):
    paired=zip(source['frames'][:k],lens['frames'][:k],strict=True)
    sensors=[]
    for f,g in paired:
        if f['name']!=g['name'] or not f['used'] or g['images']!=f['images']:
            raise ValueError('Changed camera identity')
        sensors.append((f['name'],Camera(**f['camera']),f['shape']))
        sensors.append((f['name']+' finite',Portrait(**g['camera']),g['shape']))
    return sensors


def evidence(frames,span):
    files=read(HERE/'h3-turns.json')['files']
    photos=[]
    for f in frames:
        p=read_photo(f['job'],files,span,f['name'],factor=f['shape'][0]//1023)
        v=Lens(**dict(vars(p.view),camera=Portrait(**f['camera'])))
        if any(f[k]!=value for k,value in v.record().items()):
            raise ValueError('Mismatched sensor')
        photos.append(replace(p,view=v))
    return photos


def agreement(model,sensor,registrations,mask):
    """Fixed local sensors and coverage for every candidate.

    Evaluate each visible sole using its own estimate of pose. The low
    camera is an input. This measures adherence, never independent truth.
    """
    from h3_closure import on_grid
    out=[]
    mesh=feet_only(model)
    a,b,c=mesh.xyz[mesh.faces.T]
    n=unit(np.cross(b-a,c-a))
    for i,tag in enumerate(('_footA','_footB')):
        cam=Portrait(**registrations[i]['camera'])
        hit,_=on_grid(cam,mesh,mask.shape)
        component=mesh.xyz[mesh.faces[:,0],0]*(1 if i==0 else -1)>0
        # The field model includes the floor. Reject exterior pixels even
        # when it has predicted an apparently strong normal there.
        y,x=np.where((hit>=0)&component[hit]&mask)
        seen=hit[y,x]
        center=mesh.xyz[mesh.faces[seen]].mean(1)
        actual=n[seen]
        desired,confidence=sensor.field(tag)(np.column_stack([x,y]))
        visible=(confidence>.94)&(center[:,1]<-.715)&(actual[:,1]<-.25)
        if visible.sum()<100:
            raise ValueError("Insufficient low camera agreement")
        dot=np.einsum('ij,ij->i',actual[visible]@cam.R.T,desired[visible])
        errors=np.degrees(np.arccos(np.clip(dot,-1.,1.)))
        out.append(dict(rays=len(errors),agreement=float(np.mean(errors<25)),median=float(np.median(errors))))
    return out


def revise(token,alias,low_alias,world,*,counts=None,constrained=True):
    """Use only the original fitted images plus Low. Keep every check out."""
    source=read_build(HOME,token)
    before=read_mesh(HOME,source)
    lens=read_build(HOME,alias)
    if lens['trial']!=token or lens['glb']!=source['glb']:
        raise ValueError('Different starting model')
    other=read_build(HOME,low_alias)
    order=read_build(HOME,other['trial'])
    frame=added(source,order)
    low=next(f for f in other['frames'] if f['name']=='Low')
    if low['job']!=frame['job'] or lens['frames'][0]!=other['frames'][0]:
        raise ValueError("Low camera measured in a different coordinate system")
    n=source['closure']['index']
    if counts is None:
        counts=(0,2,n)
    if any(not 0<=k<=n for k in counts):
        raise ValueError("Lock count")
    capture=common(source)
    controls=[f['name'] for f in capture['frames']]
    base=[f for f in lens['frames'] if f['used']]+[low]+[f for f in lens['frames'] if f['name'] in controls]
    if len(base)!=n+5 or len({f['job'] for f in base})!=len(base):
        raise ValueError("Repeated exposure or missing check")
    poses=evidence(base,source['span'])
    photo=poses[n]
    target=Sensor(frame)
    registrations=evaluate(before,photo,np.array(world),photo.view.camera)
    calibration=key(dict(photos=base,controls=controls,source=token))
    code={p:digest(HERE/(p+'.py')) for p in ('h3_sole','h3_occluded','h3_sole_replay',
          'h3_palm','h3_clearance','h3_lens_review','h3_ground','h3_check_regions','h3_boundary_fit')}
    inputs={f['job']:source['inputs'][f['job']] for f in base if f['name']!='Low'}
    inputs[low['job']]=other['inputs'][low['job']]
    cache=Cache(HOME,False)
    rows={}
    full=cameras(source,lens,n)
    proof,seen=witness(before,full)
    for count in counts:
        protected=full[:count*2]
        cfg=dict(parent=token,calibration=calibration,locks=count,code=code,native=sources(),constrained=constrained,
                 low=inputs[low['job']],supplement=read(HERE/'h3-sensors.json')[low['job']],
                 pose=registrations)
        def run(out):
            log=[]
            info=[]
            result=before
            if count:
                fixed=seen if count==n else witness(before,protected)[1]
                changed,info=adjust(before,fixed,frame,registrations,constrained=constrained)
                result,log=coasts(before,changed,protected,fixed)
            changed=np.any(result.xyz!=before.xyz,axis=1)
            if (count and not changed.any()) or np.any(changed&(before.xyz[:,1]>=-.68)):
                raise ValueError('Invalid support for sole changes')
            if not np.array_equal(before.faces,result.faces):
                raise ValueError('Changed topology')
            # Low supplied normals only. Keep the original depth support and
            # flag interpolated regions and any unobserved surface.
            support=fit.support(result,[p.view for p in poses[:n]],LIMIT)
            prior=np.maximum(result.prior,(support==0).astype('f'))
            result=replace(result,prior=prior)
            path=out/'surface.glb'
            result.export(path,support)
            check,measure=Surface.reload(path)
            if not all(np.array_equal(a,b) for a,b in (
                (result.xyz,check.xyz),(result.faces,check.faces),(prior,check.prior),(support,measure))):
                raise ValueError("Changed exported mesh")
            topology=surface.topology(check.xyz,check.faces)
            if not topology['closed'] or topology['euler']!=2 or detect(check.xyz,check.faces)[0]:
                raise ValueError('Invalid exported geometry')
            angles=agreement(check,target,registrations,photo.view.foreground)
            normals,_=face_geometry(check.xyz,check.faces)
            held=[samples(p,windows(p),check,normals)['feet'] for p in poses[-4:]]
            return dict(moved=int(changed.sum()),guard=log,diagnostics=info,low=angles,held=held,
                        stats=dict(topology=check.topology(),supplied=int((prior>0).sum()),
                            unsupported=int((support==0).sum()),
                            views=checks.measure(check,[p.view for p in poses],LIMIT)))
        folder,meta=cache.stage('Sole registration',cfg,run)
        glb=cache.blob(cache.read(folder/'surface.glb'),'glb')
        fields=[dict(f,used=bool(count)) if f['name']=='Low' else f for f in base]
        label=f'{n} views · '+(f'{"fixed" if constrained else "taper"} · lock {count}' if count else 'before low')
        record=dict(lens,subject='orla-soles',title="Orla · Low camera",stage='low-'+folder.name[:16],
                    source="Sole registration",label=label,frames=fields,inputs=inputs,
                    registration=calibration,calibration=calibration,stats=meta['stats'],
                    glb=glb,solver=folder.name,check=folder.name,settings=cfg,
                    decision="Each foot has its own pose for the low normal field. Review cameras are identical across trials. Support counts the original depth images.",
                    note=f"Same {n}-view starting mesh. {count} prior camera pairs protected. {meta['moved']:,} moved vertices.")
        ident=cache.blob(encode(record),'json').split('.')[0]
        entry=dict({k:record[k] for k in ('subject','title','task','stage','label','registration','calibration')},key=ident)
        atomic(HOME/'review/catalog'/(ident+'.json'),encode(entry))
        final=read_mesh(HOME,read_build(HOME,ident))
        if not count and not np.array_equal(final.xyz,before.xyz):
            raise ValueError('Moved control')
        after=witness(final,full)[0] if count else proof
        changes=[name for name in proof if proof[name]!=after[name]]
        if any(name+'@'+str(q) in changes for name,_,_ in protected for q in (1,2)):
            raise ValueError('Changed locked first hit on reload')
        rows[str(count)]=dict(alias=ident,moved=meta['moved'],changed=changes,low=meta['low'],
                              held=meta['held'],locks=count)
        print(ident,'locks',count,'changed',len(changes),'moved',meta['moved'],'field',
              np.round([100*r['agreement'] for r in meta['low']],1),'held',
              np.round(100*np.mean(meta['held'],axis=0),2),flush=True)
    return dict(order=n,source=token,cameras=registrations,proof=proof,results=rows)
