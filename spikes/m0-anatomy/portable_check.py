"""Check all runtime points and triangles, including a new action built after import."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
import bpy
import numpy as np
from scipy.spatial.transform import Rotation
from thrum_pipeline.verify import evaluate_reload_gate,evaluate_deformation_gate,audit_glb_structure
from thrum_pipeline.export.reduction import skin
from portable_model import Bridge, CATALOG, TRACKS, CLIP_LENGTH, DEST, ORIGIN, inverse_skin, affine, unit
from recast import NAME, import_glb, activate, yaw, replace_motion
from body.differential import transported
from head_build import vertices, oriented
from head_audit import crossings
from study import aggregate, dump, oral_seams
import clay


def reference(model,action,f):
    """Independent expected world points from the source Blender studies.

    For the new action, rotate Head and descendants about the bind pivot.
    Reapply those bones to the source local surface without changing the
    correction curves. No imported data or GLB positions enter this path.
    """
    if action!=NAME:
        body,face=TRACKS[action]
        return model.sample(CATALOG[body][0]+f,CATALOG[face][0]+f)
    t,p=model.sample(CATALOG['Twist'][0]+f,CATALOG['Vowel'][1]-f)
    i=model.hid
    turn=np.eye(4)
    turn[:3,:3]=Rotation.from_rotvec([0.,0.,yaw(f)]).as_matrix()
    pivot=model.bind[i,:3,3]
    turn[:3,3]=pivot-turn[:3,:3]@pivot
    left=t[i]@turn@np.linalg.inv(t[i])
    next_t=t.copy()
    next_t[[i,*range(model.n-8,model.n)]]=left@t[[i,*range(model.n-8,model.n)]]
    result={}
    for name,obj in model.parts.items():
        local,_=inverse_skin(obj.v,obj.w,t,p[name])
        result[name]=skin(obj.v+local,obj.w,next_t[:,:3])
    return next_t,result


def read_attr(attr,n):
    if attr.domain!='POINT' or len(attr.data)!=n:raise ValueError('Bad witness domain')
    value=np.empty(n,'f')
    attr.data.foreach_get('value',value)
    index=value.astype(int)
    if not np.array_equal(index,value):raise ValueError('Nonintegral material ID')
    return index


def bind_check(model,arm,objs):
    if len(bpy.data.texts) or bpy.context.scene.render.fps!=60:raise ValueError('Unexpected script or clock')
    for data in [*bpy.data.objects,*bpy.data.shape_keys,*bpy.data.materials]:
        if data.animation_data and data.animation_data.drivers:raise ValueError('Unexpected driver')
    if set(objs)!=set(model.parts) or len(arm.data.bones)!=model.n:raise ValueError('Wrong part inventory')
    for name,parent in zip(model.names,model.parents):
        bone=arm.data.bones[name]
        if (bone.bbone_segments!=1 or not bone.use_deform or
                (bone.parent.name if bone.parent else None)!=(None if parent<0 else model.names[parent])):
            raise ValueError(f'Bad joint {name}')
    remap={}
    summary={}
    base={}
    colors={}
    for name,part in model.parts.items():
        obj=objs[name]
        mesh=obj.data
        if len(obj.modifiers)!=1 or obj.modifiers[0].type!='ARMATURE' or obj.modifiers[0].object!=arm:
            raise ValueError('Wrong deformer')
        n=len(mesh.vertices)
        sid=read_attr(mesh.attributes['_SID'],n)
        vid=read_attr(mesh.attributes['_VID'],n)
        if not (np.array_equal(np.sort(sid),np.arange(len(part.ids))) and np.array_equal(part.ids[sid],vid)):
            raise ValueError('Runtime point correspondence changed')
        sort=np.argsort(sid)
        first=np.unique(part.ids,return_index=True)[1]
        remap[name]=(sort,first)
        tri=np.empty((len(mesh.loop_triangles),3),'i')
        mesh.loop_triangles.foreach_get('vertices',tri.ravel())
        if not np.array_equal(oriented(part.indices),oriented(sid[tri])):
            raise ValueError('Runtime material split changed')
        v=np.empty((n,3),'f')
        mesh.vertices.foreach_get('co',v.ravel())
        pos=affine(np.asarray(obj.matrix_world),v[sort])
        bind=evaluate_reload_gate(part.v[part.ids],pos)
        if bind['peak_mm']>.002:raise ValueError('Bind drift')
        base[name]=pos
        loops=np.empty(len(mesh.loops),'i')
        mesh.loops.foreach_get('vertex_index',loops)
        uv=np.empty((len(loops),2),'f')
        if len(mesh.uv_layers)!=1:raise ValueError('Wrong UV count')
        mesh.uv_layers.active.data.foreach_get('uv',uv.ravel())
        if uv.min()<0 or uv.max()>1 or not np.allclose(uv,part.atlas[sid[loops]],atol=2.e-7,rtol=0.):
            raise ValueError('UV split mismatch')
        color=mesh.color_attributes.active_color
        if color.domain!='CORNER':raise ValueError('Expected Blender corner colors')
        rgba=np.empty((len(loops),4),'f')
        color.data.foreach_get('color',rgba.ravel())
        c=np.empty(n,'f')
        c[loops]=rgba[:,0]
        if np.max(abs(c[loops]-rgba[:,0]))>1.e-6 or np.min(rgba[:,3])<.999:
            raise ValueError('Non-opaque or non-constant corner witness')
        colors[name]=c[sort][first]
        if abs(colors[name]-part.light).max()>.006:raise ValueError('Changed clay or iris')
        if name.startswith('Eye') and (len(mesh.materials)!=1 or colors[name].min()>.08 or colors[name].max()<.6):
            raise ValueError('Eye cover or lost pupil witness')
        names={g.index:model.names.index(g.name) for g in obj.vertex_groups}
        maxweight=0
        for vertex in mesh.vertices:
            groups=vertex.groups
            maxweight=max(maxweight,len(groups))
            x=vid[vertex.index]
            if abs(sum(g.weight for g in groups)-1)>2.e-6 or any(
                    abs(g.weight-part.w[x,names[g.group]])>1.e-6 for g in groups):
                raise ValueError('Changed weights')
        if maxweight>4:raise ValueError('Lost four-weight limit')
        summary[name]=dict(bind=bind,uv_min=uv.min(0),uv_max=uv.max(0),max_weights=maxweight,
             shade_range=[colors[name].min(),colors[name].max()],object_name=obj.name)
    return remap,summary,base,colors


def rotations(model,transforms):
    q=Rotation.from_matrix(transforms[:,:3,:3]).as_quat()
    for i,parent in enumerate(model.parents):
        if parent!=-1 and q[i].dot(q[parent])<0:q[i]*=-1
    return {k:transported(unit(p.w@q),p.t) for k,p in model.parts.items()}


def gate(model,base,pose,rot,stage,f):
    """Use the verified runtime split itself for every imported triangle."""
    for name,part in model.parts.items():
        tri=part.indices if stage=='evaluated_runtime' else part.t
        v=base[name] if stage=='evaluated_runtime' else part.v
        for region,idx in part.groups.items():
            r=evaluate_deformation_gate(v,pose[name],tri[idx],region=region,stage=stage,
                    local_rotations=rot[name][idx])
            yield dict(frame=f,part=name,count=len(idx),**asdict(r))


def head_view(model,transforms,p):
    m=np.linalg.inv(transforms[model.hid])
    return {name:(affine(m,v)-ORIGIN)*1000 for name,v in p.items()}


def geometry(model,pos,transforms,colors):
    placed=head_view(model,transforms,pos)
    data=clay.assemble({k:(p.v,p.t) for k,p in model.parts.items()},placed)
    data[2][:,0]=np.concatenate([colors[k] for k in model.parts])/.46
    return data


def first_hit(model,transforms,pos,colors):
    data=geometry(model,pos,transforms,colors)
    out={}
    for camera in ('Front','Oblique'):
        az,el=clay.CAMERAS[camera]
        _,owner,_,tri=clay.render(data,az,el,w=1360,h=440,span=136,center=[0,0,0],ids=True,samples=2)
        out[camera]={}
        for name in ('EyeLeft','EyeRight'):
            hits=owner==list(model.parts).index(name)
            triangles=data[1][tri[hits]]
            gray=data[2][triangles,0].mean(1)*.46
            out[camera][name]=dict(visible_px=int(hits.sum()),iris_px=int((gray<.40).sum()),
                                   pupil_px=int((gray<.135).sum()))
    return out


def check_clip(model,arm,objs,association,base,colors,action,folder):
    start=time.monotonic()
    keys=list(model.parts)
    parts={k:(p.v*1000,p.t) for k,p in model.parts.items()}
    seam=oral_seams(model.head.parts)
    dg=bpy.context.evaluated_depsgraph_get()
    rows=[]
    frames=[]
    stream=np.lib.format.open_memmap(folder/(action+'.npy'),mode='w+',dtype='f',
         shape=(CLIP_LENGTH,sum(len(p.v) for p in model.parts.values()),3))
    transforms=[]
    for f in range(CLIP_LENGTH):
        bpy.context.scene.frame_set(f)
        dg.update()
        mat,expected=reference(model,action,f)
        transforms.append(mat)
        runtime={}
        collapsed={}
        split_error=0.
        for k,part in model.parts.items():
            sort,first=association[k]
            actual=vertices(objs[k],dg)[sort]
            runtime[k]=actual
            collapsed[k]=actual[first]
            split_error=max(split_error,np.linalg.norm(actual-collapsed[k][part.ids],axis=1).max()*1000)
        stream[f]=np.concatenate(list(collapsed.values()))
        ref=np.concatenate([expected[k][model.parts[k].ids] for k in keys])
        got=np.concatenate([runtime[k] for k in keys])
        check=evaluate_reload_gate(ref,got)
        per={k:evaluate_reload_gate(expected[k][p.ids],runtime[k]) for k,p in model.parts.items()}
        quats=rotations(model,mat)
        rows.extend(gate(model,None,expected,quats,'post_corrective',f))
        rows.extend(gate(model,base,runtime,quats,'evaluated_runtime',f))
        world=arm.evaluated_get(dg)
        pivots=np.asarray([world.matrix_world@world.pose.bones[k].head for k in model.names])
        joints=evaluate_reload_gate((mat@model.bind)[:,:3,3],pivots)
        cuts,_=crossings({k:v*1000 for k,v in collapsed.items()},parts)
        seams={k:np.linalg.norm(collapsed['OralFloor'][a]-collapsed[k][b],axis=1).max()*1000
               for k,(a,b) in seam.items()}
        a,b,c=collapsed['Body'][parts['Body'][1]].transpose(1,0,2)
        volume=(a*np.cross(b,c)).sum()/6
        eye=first_hit(model,mat,collapsed,colors) if f in (0,15,30,45,60) else None
        frames.append(dict(frame=f,dense=check,parts=per,pivots=joints,duplicate_mm=split_error,
                 assigned_seams_mm=seams,volume_m3=volume,eye_10px_per_mm=eye,
                 strict_crossings={k:len(v) for k,v in cuts.items()}))
        if f in (0,30,60):
            print(action,f,'p99, peak, joint mm',*(round(x,6) for x in
                 (check['p99_mm'],check['peak_mm'],joints['peak_mm'])),frames[-1]['strict_crossings'],
                 round(time.monotonic()-start,1),'s',flush=True)
    stream.flush()
    np.save(folder/(action+'-joints.npy'),transforms)
    dump(folder/(action+'-gates.json'),rows)
    dump(folder/(action+'-frames.json'),frames)
    result={}
    for stage in ('post_corrective','evaluated_runtime'):
        subset=[r for r in rows if r['stage']==stage]
        result[stage]=dict(all=aggregate(subset),
             by_class={code:aggregate([r for r in subset if r['region_class']==code]) for code in ('facial','body')},
             by_region={region:aggregate([r for r in subset if r['region']==region])
                        for region in sorted(set(r['region'] for r in subset))})
    cuts={x['frame']:x['strict_crossings'] for x in frames if x['strict_crossings']}
    ocular={x['frame']:x['eye_10px_per_mm'] for x in frames if x['eye_10px_per_mm']}
    visible=all(row['pupil_px']>0 for row in ocular[60]['Front'].values())
    if action=='Twist_Blink':
        visible=visible and not any(r['visible_px'] for view in ocular[30].values() for r in view.values())
    result.update(num_frames=len(frames),vertex_count=frames[0]['dense']['vertex_count'],
        p99_mm=max(f['dense']['p99_mm'] for f in frames),peak_mm=max(f['dense']['peak_mm'] for f in frames),
        joint_peak_mm=max(f['pivots']['peak_mm'] for f in frames),
        split_peak_mm=max(f['duplicate_mm'] for f in frames),
        oral_seam_peak_mm=max(max(f['assigned_seams_mm'].values()) for f in frames),
        min_volume_m3=min(f['volume_m3'] for f in frames),strict_crossings=cuts,eye_10px_per_mm=ocular,
        passed=visible and not cuts and all(r['passed'] for r in rows) and
            all(r['dense']['passed'] and r['pivots']['passed'] and r['volume_m3']>0 and
                r['duplicate_mm']<.001 and all(v['passed'] for v in r['parts'].values()) for r in frames))
    print(action,result['passed'],'failures',[(r['frame'],r['reasons']) for r in rows if not r['passed']][:4],
        'crossing frames',len(cuts),'ocular',visible,flush=True)
    return result


def file_hash(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def run():
    model=Bridge()
    # Read source Blender results before replacing the scene with a GLB import.
    for f in range(62,184):model.evaluate_body(f)
    path=DEST/'mara.glb'
    initial=file_hash(path)
    structure=audit_glb_structure(path,uv_tolerance=0.)
    assert structure['passed'] and structure['animation_count']==2
    arm,objs=import_glb()
    association,bind,base,colors=bind_check(model,arm,objs)
    np.savez(DEST/'colors.npz',**colors)
    result={}
    for action in (*TRACKS,NAME):
        if action==NAME:
            replace_motion(arm,objs)
            # Verify that the independent replacement touched actions only.
            _,_,newbind,_=bind_check(model,arm,objs)
            if any(not np.array_equal(newbind[k],base[k]) for k in base):
                raise ValueError('Replacement altered the bind')
        elif action=='Reach_AA':
            if arm.animation_data.action.name!=action:raise ValueError('Wrong default take')
        else:activate(arm,objs,action)
        result[action]=check_clip(model,arm,objs,association,base,colors,action,DEST)
    bpy.context.scene.frame_set(0)
    bpy.ops.wm.save_as_mainfile(filepath=str(DEST/'recast.blend'),compress=True)
    passed=all(v['passed'] for v in result.values()) and initial==file_hash(path)
    dump(DEST/'verification.json',dict(passed=passed,glb_sha256=initial,bind=bind,actions=result))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not passed:raise RuntimeError('See portable/verification.json')


if __name__=='__main__':run()

