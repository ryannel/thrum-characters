"""Rebuild the moving portrait from camera evidence only, without a groom.

The geometry checkpoint is plain arrays plus JSON so a skin iteration need
not rerun the full dental-contact solve. It is not a distributable asset.
"""
import json
from pathlib import Path
from time import monotonic
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from base import triangles, catmull, ramp
from mesh import Mesh
from glb import Document
from banana import sha
from . import actor


def plain(item):
    if isinstance(item,Path):
        return str(item)
    if isinstance(item,np.ndarray):
        return item.tolist()
    if isinstance(item,np.generic):
        return item.item()
    raise TypeError(type(item).__name__)


def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False,default=plain)+'\n')


def save_meshes(folder,parts):
    arrays={}
    keys=[]
    for i,part in enumerate(parts):
        attrs={}
        for key in ('v','f','uv','ft','w','colors','custom_n','normal_faces'):
            a=getattr(part,key)
            if a is not None:
                attrs[key]=f'{i}.{key}'
                arrays[attrs[key]]=a
        shapes={k:f'{i}.shape.{k}' for k in part.shapes}
        arrays.update({tag:part.shapes[k] for k,tag in shapes.items()})
        keys.append(dict(name=part.name,material=part.material,attrs=attrs,shapes=shapes))
    np.savez(folder/'geometry.npz',**arrays)
    return keys


def load_meshes(folder,info):
    if sha(folder/'geometry.npz')!=info['geometry']:
        raise ValueError('Different geometry')
    with np.load(folder/'geometry.npz',allow_pickle=False) as data:
        return [Mesh(row['name'],material=row['material'],
                     **{k:data[ix] for k,ix in row['attrs'].items()},
                     shapes={k:data[ix] for k,ix in row['shapes'].items()}) for row in info['parts']]


def transfer_detail(head,sculpt,fit):
    """Project the high-resolution neutral residual into the motion mesh basis.
    Match by subdivision correspondence. Never snap to an adjacent inner lip."""
    from anatomy import head_topology
    from .strain import limit
    ids,q,*_=head_topology()
    S,f=catmull(len(ids),q)
    U,_=catmull(len(head.v),f)
    with np.load(sculpt/'cage.npz') as data:
        v=S@data['body'][ids]
        distance,index=cKDTree(data['subdivision']).query(U@v)
        delta=data['offsets'][index]
    keep=distance<1e-5
    if keep.mean()<.85:
        raise ValueError('Lost subdivision correspondence')
    A=U[keep]
    move=spsolve((A.T@A+.28*sparse.eye(A.shape[1])).tocsc(),A.T@delta[keep])
    # Transition to the animated lining in projected pupil-span units.
    # Jaw pressure, seal, corneal clearance and chart seams own those rows.
    x,y,z=v.T/fit.cfg['pupilSpanMm']
    left=abs(x)
    eye=ramp(.43,.21,abs(left-.49))*ramp(.38,.17,abs(y))
    lips=ramp(.76,.49,left)*ramp(.62,.27,abs(y+1.04))
    mask=ramp(-1.90,-1.37,y)*(1-np.maximum(eye,lips)*ramp(-1.1,-.46,z))
    mask*=np.asarray(U[~keep].sum(0)).ravel()==0
    move,stats=limit(v,triangles(f),move*mask[:,None],mask==0)
    head.v+=move*.01
    return dict(matched=float(keep.mean()),rmsMm=float(np.sqrt((move**2).sum()/len(move))),
                maxMm=float(np.linalg.norm(move,axis=1).max()),strain=stats)


def prepare(source,work,sculpt):
    from anatomy import join_skin, mouth_interior, eye_geometry
    from lids import lids
    from dentition import dentition
    from dental_lod import compact
    from folds import bake_folds
    from tongue import papillae
    from pupil import settings
    from oral_light import traces
    from vault_mesh import refine
    from bake import iris
    start=monotonic()
    def log(label):
        print(source.name,label,round(monotonic()-start,1),'seconds',flush=True)
    d=actor.stage(source,work)
    maps=d/'maps'
    fit,report=actor.from_cage(d,sculpt,work/'cache')
    actor.calibrate(fit,report)
    shapes,joints,h,neck=actor.animate(fit)
    transfer=transfer_detail(h,sculpt,fit)
    log('animating')
    # The entire character is measured in model mm. Match the clay export
    # exactly instead of deriving a new head scale from the outfit.
    doc=Document(joints,0,.1,source.name)
    info=dict(subject={k:fit.cfg[k] for k in ('name','height','faceOnly','performance') if k in fit.cfg},
              pupilSpanMm=fit.cfg['pupilSpanMm'],springs=[],ocular=settings(fit),
              motionPrior={k:fit.identity[k] for k in ('observed','inferred','priorSha256')})
    info['subject']['faceOnly']=True
    info['ipd']=.001*info['pupilSpanMm']
    iris(fit,maps)
    papillae(fit)
    bake_folds(fit,h,maps)
    info['ocular']['contact']=(maps/'blink-format.txt').read_text()=='contact'
    if hasattr(fit,'lid_report'):
        info['orbital']={k:{pose:r['fitted'] for pose,r in values.items()} for k,values in fit.lid_report.items()}
    log('eyelids, iris and wrinkles')
    doc.material('Iris',[1]*3,.185,dict(base=maps/'iris.png'))
    doc.material('Tongue',[.99,.944,.929],.278,dict(base=maps/'tongue.jpg',normal=maps/'tongue-n.jpg'))
    doc.material('Mouth',[.162,.041,.039],.47,double=True)
    margins=lids(fit,h,joints,0,doc)
    arches=[compact(m) for m in dentition(fit,joints,doc,0,skin=h)]
    log('teeth')
    inside=mouth_interior(fit,shapes,joints,0,arches,h,h)
    meshes=[h,*margins,*arches,*inside,*eye_geometry(fit,joints,0)]
    log('articulated mouth')
    seam=join_skin(h,neck)
    info['oralLight']=traces(fit,shapes,next(m for m in meshes if m.name=='Teeth'),doc.ground,doc.scale,h)
    info['vaultBudget']=max(0,45000-sum(len(triangles(m.f)) for m in meshes))
    meshes[0]=refine(fit,h,info['vaultBudget'])
    meshes.append(neck)
    table=save_meshes(work,meshes)
    meta=dict(parts=table,geometry=sha(work/'geometry.npz'),inputs=report['inputs'],
              cage=report['cage'],sculpt=report['sha256'],references=sha(work/'references.json'),
              origin=[0.,fit.eye_y,fit.eye_z],mouth=fit.v[474],oralOrigin=fit.dental_origin,
              motion=sha(work/'cache/motion.json'),
              joints=joints,materials=doc.material_inputs,public=info,transfer=transfer,
              registration=fit.registration,
              eyes=fit.eyes,traces=[[k,s,record[0]] for (k,s),record in getattr(fit,'eyeTraces',{}).items()],
              seam=int(seam),seconds=monotonic()-start)
    save(work/'assembly.json',meta)
    log('geometry ready')


def export(source,work,sculpt,dest):
    """Portable portrait plus the standard Thrum studio sidecars. No catalog write."""
    from portable import portrait
    from observations import load
    from strain import atlas
    from exported import joint_origins
    d=work/'sources'/source.name
    maps=d/'maps'
    saved=json.loads((work/'assembly.json').read_text())
    bake=json.loads((work/'material.json').read_text())
    refs=json.loads((work/'references.json').read_text())
    if (sha(work/'references.json')!=saved['references'] or
            any(sha(d/k)!=v or sha(source/k)!=v for k,v in refs.items()) or
            bake['assembly']!=sha(work/'assembly.json') or
            any(sha(maps/k)!=v for k,v in bake['textures'].items())):
        raise ValueError('Different source or material')
    fit,report=actor.from_cage(d,sculpt,work/'cache')
    if report['sha256']!=saved['sculpt'] or report['cage']!=saved['cage']:
        raise ValueError('Motion checkpoint belongs to a different sculpt')
    if not np.allclose(saved.get('registration',{}).get('translationMm',[0.,0.]),
                       fit.registration['translationMm'],atol=1.e-7,rtol=0.):
        raise ValueError('Motion and neutral registration differ')
    if saved.get('motion') and sha(work/'cache/motion.json')!=saved['motion']:
        raise ValueError('Changed animation calibration')
    fit.identity=json.loads((work/'cache/motion.json').read_text())
    fit.eyes=[(np.asarray(c),np.asarray(r),np.asarray(ids)) for c,r,ids in saved['eyes']]
    fit.eyeTraces={(k,s):(np.asarray(line),{}) for k,s,line in saved['traces']}
    fit.studies=load(fit,mouth_offset=fit.mouth_offset)
    meshes=load_meshes(work,saved)
    if bake.get('colour',{}).get('hairFree'):
        meshes=[mesh for mesh in meshes if mesh.material!='Lashes']
        fit.clean_surface=True
    info=saved['public']
    info['strainAtlas']=atlas(fit,next(m for m in meshes if m.name=='Face'),maps)
    joints={k:(np.asarray(p),np.asarray(q),parent) for k,(p,q,parent) in saved['joints'].items()}
    doc=Document(joints,0,.1,source.name)
    for k,data in saved['materials'].items():
        if data.get('maps'):
            data['maps']={tag:Path(path) for tag,path in data['maps'].items()}
        doc.material_inputs[k]=data
    for region,prefix in [('Skin',''),('Neck','neck-')]:
        doc.material_inputs[region]=dict(name=region,color=[1.]*3,rough=1.,
            maps={k:maps/(prefix+file) for k,file in [('base','base.jpg'),('normal','normal.jpg'),('orm','orm.png')]})
    # Use the same portable export path as the normal portrait build.
    # Hair registration is deliberately absent.
    manifest=portrait(doc,fit,meshes,dest,info)
    clip=dest/'face.glb'
    info['clips']=manifest['clips']
    info['levels']={'0':dict(triangles=manifest['triangles'],parts=manifest['parts'])}
    info['oralLight']=manifest['oralLight']
    # Studio expects an eye-frame origin in metres. Recover translation
    # from the actual written eye joints after the portable neck cut.
    eye_bones=('EyeLeft','EyeRight')
    positions=joint_origins(clip,eye_bones)
    center=np.asarray(saved['origin'])
    eye=np.mean([positions[k]+(center-joints[k][0])*.1 for k in eye_bones],axis=0)
    info['eye']=eye.tolist()
    face=next(m for m in meshes if m.name=='Face')
    lo,hi=np.percentile((face.v[:,1]-fit.eye_y)*.1,[0,100])
    info['framing']=dict(centerY=(hi+lo)/2.,faceDistance=2.84*(hi-lo),
                         pivotZ=(face.v[:,2].min()-fit.eye_z)*.0414,
                         mouth=((np.asarray(saved['mouth'])-center)*.1).tolist(),
                         mouthDistance=.215,eyeDistance=(info['ipd']+.054)/.46)
    info['research']=dict(published=False,sculpt=report['sha256'],inputs=saved['inputs'],
                          kind='Animated portrait study',geometry=saved['geometry'])
    info['resources']={p.name:sha(p) for p in dest.glob('*.png')}
    info['resources']['lod0.glb']=sha(clip)
    save(dest/'asset.json',info)
