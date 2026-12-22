"""Audit an ordered partial surface and compare it with the original stamp."""
from dataclasses import replace
import numpy as np
from h3_closure import Surface,read_mesh,read_build,HERE,key,digest,checks,fit,LIMIT
from h3_ordered import publish,witness,guard,score_report
from h3_opening import reveal,select,check_visible
from h3_transverse import detect
from h3_realign import registration_record,ceiling
from h3_bends import bends
from sculpt.sequence import compare


def show(cache,model,views,source,trial,profile,label,prior=None,*,sealed=False,registration=None,prepared=None):
    base=registration_record(read_build(cache.home,source),views)
    active=[v for v,f in zip(views,base['frames'],strict=True) if f['used']]
    count=len(active)
    if base['sequence']['index']!=count or active[-1].name!=base['diagnostic']['stage']['view']:
        raise ValueError('Observation and calibration disagree')
    before=None
    parent=None
    old=None
    retained={}
    if prior is not None:
        parent,old,retained=prior
        previous=read_build(cache.home,parent)
        if previous['calibration']!=base['calibration'] or count!=previous['sequence']['index']+1:
            raise ValueError('Missing prior stage')
        before=read_mesh(cache.home,previous)
    elif count!=1:
        raise ValueError('Start from the front')
    if prepared is None:
        shape,index=reveal(model,active[-1],old,seal=sealed)
    else:
        order,count_faces=prepared
        faces=np.arange(len(model.faces) if sealed else count_faces,dtype='i')
        shape,index=select(model,faces,order)
    check_visible(model,active[-1],shape,index)
    if before is not None:
        if not (np.array_equal(shape.faces[:len(before.faces)],before.faces) and
                np.array_equal(shape.xyz[:len(before.xyz)],before.xyz)):
            raise ValueError('Changed previously committed geometry')
    support=fit.support(shape,active,LIMIT)
    mark=(support==0)|(shape.prior>0)
    shape=replace(shape,prior=mark.astype('f'))
    def export(out):
        path=out/'surface.glb'
        shape.export(path,support)
        actual,seen=Surface.reload(path)
        if any(not np.array_equal(a,b) for a,b in (
                (actual.xyz,shape.xyz),(actual.faces,shape.faces),(actual.prior,shape.prior),(support,seen))):
            raise ValueError('Changed GLB')
        proof=witness(actual,base['frames'][:count])
        guard(retained,proof)
        t=actual.topology()
        if (bool(t['boundaryEdges'])==sealed or t['nonmanifoldEdges'] or
                t['components']!=1 or detect(actual.xyz,actual.faces)[0]):
            raise ValueError('Unexpected crossing or open edge')
        stage=dict(view=active[-1].name,after=compare(active[-1],actual,before),
                   verified={k:dict(changed=0,filled=0) for k in proof},triangles=len(actual.faces))
        if before is None:
            stage['support']=int((active[0].foreground&~active[0].valid).sum())
        else:
            stage['before']=compare(active[-1],before)
            stage['ceiling']=ceiling(stage['before'])
            if stage['after']['iou']>stage['ceiling']+1e-8:
                raise ValueError('Previous geometry no longer contributes all outside pixels')
        return dict(proof=proof,stage=stage,stats=dict(views=checks.measure(actual,views,LIMIT),
                     topology=t,supplied=int(mark.sum()),unsupported=int((support==0).sum()),
                     bends=bends(actual)))
    identity=key([digest_array(x) for x in (shape.xyz,shape.faces,shape.prior,support)])
    folder,data=cache.stage('Show '+str(count),dict(code=[digest(HERE/name) for name in
                                ('h3_reveal.py','h3_bends.py','h3_realign.py','h3_ordered.py')],
                                mesh=identity,parent=parent,camera=source,calibration=base['calibration']),export)
    guard(retained,data['proof'])
    family=key([base['sequence']['family'],trial,profile,digest(HERE/'h3_reveal.py')])
    seq=dict(base['sequence'],profile=profile,family=family)
    glb=cache.blob(cache.read(folder/'surface.glb'),'glb')
    note=('Single closed exterior.' if sealed else 'Visible surface only. Unmeasured regions remain open.')
    calibration=trial.get('recipe',{}).get('calibrate')
    if calibration:
        labels=', '.join(base['frames'][i]['name'] for i in calibration)
        note+=' Head depth set from landmarks in '+labels+' before the first lock.'
    if trial.get('preflight'):
        note+=' '+trial['preflight']
    name=active[-1].name
    diag=dict(stage=data['stage'],pose=base['diagnostic']['pose'],registration=registration,
              pixels={k:v['first'] for k,v in data['proof'].items()},sheet=True)
    row=dict(base,stage=f'{profile}-{family[:16]}-{count:02}',sequence=seq,source='Predicted fields',
             parent=parent,diagnostic=diag,label=f'{count:02} · {name} · {label}',note=note,
             decision='The solver fits observed range and normals. '+note,
             settings=dict(base['settings'],trial=trial),cameraParent=source,
             glb=glb,stats=data['stats'],solver=folder.name,check=folder.name)
    token=publish(cache,row)
    stats=data['stats']['views']
    print(token,name,score_report(stats,[name]),'held',score_report(stats,seq['control']),
          data['stats']['topology']['components'],'pieces',flush=True)
    return token,index,data['proof']


def digest_array(a):
    from sculpt.store import digest
    return digest(np.ascontiguousarray(a).tobytes())
