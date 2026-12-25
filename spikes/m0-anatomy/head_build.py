"""Build, save, reopen and sample each real Blender study at 60 Hz."""
import argparse
import time
import bpy
import numpy as np
from mathutils import Vector
from trial import ACTORS, CHANNELS, TAKES, with_eyes
from study import Trial, CANDIDATES, CLOCK, RIGID, samples, path_for, dense, dump, digest, reports, rigid
from head_rig import HeadRig, JOINTS, PARENTS, pose_curves, factor
from strain import temporal
from body.build import action, fcurve
from clay import eye_value, CAMERAS, view


def clay_material(name,gray,eye=False):
    mat=bpy.data.materials.new(name)
    mat.diffuse_color=(gray,gray,gray,1)
    mat.use_nodes=True
    shader=mat.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Roughness'].default_value=.62 if not eye else .34
    shader.inputs['Base Color'].default_value=mat.diffuse_color
    if eye:
        node=mat.node_tree.nodes.new('ShaderNodeVertexColor')
        node.layer_name='Witness'
        mat.node_tree.links.new(node.outputs['Color'],shader.inputs['Base Color'])
    return mat


def cameras(scene):
    scene.render.engine='CYCLES'
    scene.cycles.samples=24
    scene.cycles.use_denoising=True
    scene.render.resolution_x=720
    scene.render.resolution_y=848
    scene.render.resolution_percentage=100
    scene.render.filepath="//cycles/"
    scene.render.film_transparent=True
    scene.world=bpy.data.worlds.new("Neutral fill")
    scene.world.color=(.15,.15,.15)
    target=Vector((0,.064,-.012))
    def aim(obj,position):
        obj.location=target+Vector(position)
        obj.rotation_euler=(target-obj.location).to_track_quat('-Z','Y').to_euler()
    for tag,(az,el) in CAMERAS.items():
        data=bpy.data.cameras.new(tag)
        data.type='ORTHO'
        data.ortho_scale=.322
        cam=bpy.data.objects.new(tag,data)
        scene.collection.objects.link(cam)
        aim(cam,view(az,el,0)[2]*.74)
        if tag=='Front':scene.camera=cam
    for name,power,size,offset in [('Bounce',2.,.48,(.15,-.54,-.06)),('Edge',5.,.30,(.41,.21,.23)),('Rake',8.,.27,(-.34,-.24,.23))]:
        lamp=bpy.data.lights.new(name,'AREA')
        lamp.energy=power
        lamp.shape='DISK'
        lamp.size=size
        obj=bpy.data.objects.new(name,lamp)
        scene.collection.objects.link(obj)
        aim(obj,offset)
        if name=='Rake':
            for start,end in CLOCK:
                for i,angle in enumerate(np.linspace(-67,67,5)):
                    aim(obj,view(0,0,float(angle))[3]*.49)
                    for key in ('location','rotation_euler'):
                        obj.keyframe_insert(data_path=key,frame=start+int((end-start)*i/4))


def install(rig,matrices,local,score,folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    prefs=bpy.context.preferences.filepaths
    prefs.save_version=0
    prefs.file_preview_type="NONE"
    scene=bpy.context.scene
    scene.render.fps=60
    scene.unit_settings.system="METRIC"
    scene.frame_start,scene.frame_end=0,CLOCK[-1][1]
    scene.timeline_markers.new('Bind',frame=0)
    for (start,end),take in zip(CLOCK,TAKES):
        scene.timeline_markers.new(take,frame=start)
        scene.timeline_markers.new('0.5',frame=(start+end)//2)
    cameras(scene)
    arm=bpy.data.objects.new('Deform',bpy.data.armatures.new('Deform'))
    scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active=arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for i,name in enumerate(JOINTS):
        bone=arm.data.edit_bones.new(name)
        bone.head=rig.pivots[i]*.001
        bone.tail=(rig.pivots[i]+[0.,10.,0.])*.001
        bone.bbone_segments=1
        bone.use_connect=False
        bone.use_deform=True
        if PARENTS[i]!=-1:
            bone.parent=arm.data.edit_bones[JOINTS[PARENTS[i]]]
    bpy.ops.object.mode_set(mode='OBJECT')
    arm.data.display_type='STICK'
    arm.show_in_front=False
    arm.select_set(False)
    arm['study']=folder.name
    arm['bind_frame']=0
    matrices=matrices.copy()
    matrices[:,:,:3,3]*=.001
    pose_curves(arm,matrices)
    trial=rig.trial
    m=trial.model
    material=clay_material('Clay',.44)
    eye_material=clay_material('Gaze',.64,True)
    inner=clay_material('Tissue',.33)
    basis=rig.controls()
    inventory={}
    for part,(v,t) in trial.parts.items():
        data=bpy.data.meshes.new(part)
        # Preserve native editable polygons. Evaluation and interchange use
        # the frozen split from the source loop order, including UV seams.
        poly=getattr(m,'polys',{}).get(part)
        if poly is not None:
            faces=[p[p>=0].tolist() for p in poly]
            chart=m.poly_uv[part][poly>=0]
        else:
            faces=t.tolist()
            chart=trial.uv[part].reshape(-1,2)
        data.from_pydata((v*.001).tolist(),[],faces,shade_flat=False)
        data.update()
        if data.validate(verbose=False):raise ValueError(f'Invalid mesh {part}')
        uv=data.uv_layers.new(name='UVMap')
        uv.data.foreach_set('uv',np.ascontiguousarray(chart,'f').ravel())
        uid=data.attributes.new('_VID','INT','POINT')
        uid.data.foreach_set('value',np.arange(len(v),dtype='i'))
        obj=bpy.data.objects.new(part,data)
        obj.parent=arm
        scene.collection.objects.link(obj)
        if part.startswith("Eye"):
            color=data.color_attributes.new(name='Witness',type='FLOAT_COLOR',domain='POINT')
            values=eye_value(v-m.eyes[part])*.72
            rgba=np.column_stack([values]*3+[np.ones(len(v))])
            color.data.foreach_set('color',rgba.astype('f').ravel())
            data.materials.append(eye_material)
        else:
            data.materials.append(inner if part in ('UpperGums','LowerGums','OralFloor','Tongue') else material)
        weights=rig.weights[part]
        for j,name in enumerate(JOINTS):
            active=np.flatnonzero(weights[:,j]>0)
            if not len(active):continue
            group=obj.vertex_groups.new(name=name)
            if (weights[active,j]==1).all():
                group.add(active.tolist(),1.,'REPLACE')
            else:
                for i in active:
                    group.add([int(i)],float(weights[i,j]),'REPLACE')
        skin=obj.modifiers.new(name='Deform',type='ARMATURE')
        skin.object=arm
        skin.use_deform_preserve_volume=False
        if poly is not None and np.any(poly[:,3]>=0):
            # An adaptive diagonal can flip as a thin lid or lip quad folds.
            # Preserve the editable cage and force the audited 0--2 split
            # for viewport, render, and exported material points alike.
            split=obj.modifiers.new(name='Material triangles',type='TRIANGULATE')
            split.quad_method='FIXED'
        keys=[]
        if part in local:
            kw=dict(controls=basis,score=score) if part=='Body' else {}
            for name,d,c in factor(local[part],**kw):
                if not keys:
                    obj.shape_key_add(name='Basis',from_mix=False)
                    bag=action(obj.data.shape_keys,part+' performance')
                key=obj.shape_key_add(name=name,from_mix=False)
                key.slider_min=-1.
                key.slider_max=1.
                key.data.foreach_set('co',np.ascontiguousarray((v+d)*.001,'f').ravel())
                fcurve(bag,key.path_from_id('value'),c)
                keys.append(name)
        n=np.array([len(f) for f in faces])
        inventory[part]=dict(vertices=len(v),triangles=len(t),tri_polygons=int((n==3).sum()),
            quad_polygons=int((n==4).sum()),face_indices_sha256=digest(t.astype('<i4')),
            uv_sha256=digest(trial.uv[part].astype('<f4')),uv_min=chart.min(0),uv_max=chart.max(0),
            max_influences=np.count_nonzero(weights,1).max(),weight_sha256=digest(weights.astype('<f4')),keys=keys)
    scene.frame_set(1)
    bpy.context.view_layer.objects.active=bpy.data.objects['Body']
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                space=area.spaces.active
                space.overlay.show_overlays=False
                space.clip_start=.001
                space.region_3d.view_distance=.43
                space.region_3d.view_location=(0.,.04,-.015)
                space.region_3d.view_rotation=(.70710678,.70710678,0.,0.)
                space.region_3d.view_perspective='ORTHO'
    bpy.ops.wm.save_as_mainfile(filepath=str(folder/'trial.blend'),compress=True)
    return inventory


def vertices(obj,dg):
    current=obj.evaluated_get(dg)
    p=np.empty((len(current.data.vertices),3),'f')
    current.data.vertices.foreach_get("co",p.ravel())
    mat=np.asarray(current.matrix_world)
    return p@mat[:3,:3].T+mat[:3,3]


def oriented(tri):
    """Canonical cyclic start and row order. A reversed triangle still fails."""
    i=(tri.argmin(1)[:,None]+np.arange(3))%3
    a=np.take_along_axis(tri,i,axis=1).astype('int64')
    if a.min()<0 or a.max()>=1<<20:
        raise ValueError('Bad triangle in head')
    return np.sort((a[:,0]<<40)+(a[:,1]<<20)+a[:,2])


def reopen(folder,trial,expected,clock):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(folder/'trial.blend'),load_ui=False,use_scripts=False)
    scene=bpy.context.scene
    if len(bpy.data.texts) or scene.render.fps!=60:
        raise ValueError('Unexpected embedded script or clock')
    dg=bpy.context.evaluated_depsgraph_get()
    objs={name:scene.objects[name] for name in trial.parts}
    posed={k:np.lib.format.open_memmap(folder/f'{k}.npy',mode='w+',dtype='f',shape=v.shape)
           for k,v in expected.items()}
    checks=[]
    topology={}
    for f,step,t,c in clock:
        scene.frame_set(f)
        dg.update()
        ref={k:v[f] for k,v in expected.items()}
        pos={k:vertices(obj,dg)*1000 for k,obj in objs.items()}
        for k,obj in objs.items():
            mesh=obj.evaluated_get(dg).data
            tri=np.empty((len(mesh.loop_triangles),3),dtype='i')
            mesh.loop_triangles.foreach_get('vertices',tri.ravel())
            if k not in topology or not np.array_equal(tri,topology[k]):
                if not np.array_equal(oriented(tri),oriented(trial.parts[k][1])):
                    raise ValueError(f'Changed material split on {k} at Blender frame {f}')
                topology[k]=tri
        for k in pos:posed[k][f]=pos[k]
        error=dense(trial.parts,ref,pos)
        if error['peak_mm']>.002:
            raise ValueError(f'Blender frame {f} changed the solved geometry by {error["peak_mm"]:.5g} mm')
        checks.append(dict(frame=f,transition=step,t=t,score=c,blender=error,**trial.audit(c,pos)))
    for v in posed.values():v.flush()
    return checks


def build(name,actor,probe=False):
    trial=Trial(name,actor)
    rig=HeadRig(trial)
    folder=path_for(name,actor)
    if probe:folder=folder.parent/'probe'/folder.name
    folder.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    clock=list(samples(actor))
    if probe:
        clock=[(i,k,t,c) for i,(_,k,t,c) in enumerate(x for x in clock if x[2] in (0.,.5,1.))]
    n=len(clock)
    matrices=np.empty((n,len(JOINTS),4,4))
    score=np.empty((n,len(CHANNELS)))
    expected={k:np.empty((n,len(v),3),'f') for k,(v,t) in trial.parts.items()}
    local={k:np.empty((n,len(v),3),float) for k,(v,t) in trial.parts.items() if k not in RIGID}
    summary=[]
    raw_checks=[]
    for f,step,t,c in clock:
        score[f]=[c[k] for k in CHANNELS]
        raw=with_eyes(trial.model,c)
        p=trial.solve(c,raw)
        matrices[f]=rig.matrices(c,p)
        offsets={}
        for k,pos in p.items():
            expected[k][f]=pos
            if k in local:
                # Defer the skin inverse until neighboring Body keys have
                # been checked together, keeping double precision here.
                local[k][f]=pos if k=='Body' else rig.local(k,matrices[f],pos)
                dist=np.linalg.norm(pos-raw[k],axis=1)
                offsets[k]=dict(peak_mm=dist.max(),p99_mm=np.percentile(dist,99),index=int(dist.argmax()))
        if t in (0.,.5,1.):
            for r in reports(trial.parts,trial.groups,raw,'pre-limit',rigid(c)):
                raw_checks.append(dict(frame=f,**r))
        summary.append(offsets)
        if t==1.:
            print(folder.name,step,round(time.monotonic()-start,1),'s',flush=True)
    interleave=[]
    v,tri=trial.parts['Body']
    if not probe:
        for a,b in CLOCK:
            weights=[]
            for f in range(a,b+1):
                c=clock[f][3]
                pairs,w=trial.model.contact(c)
                w=w.copy()
                if len(pairs):w[np.asarray(pairs)[:,:3].astype(int).ravel()]=0.
                if f in (a,b,(a+b)//2) or max(c['seal'],c['blink'])>=.99999:
                    w[:]=0.
                weights.append(w)
            source=local['Body'][a:b+1]
            corrected,initial=temporal(v,tri,source,np.array(weights))
            drift=np.linalg.norm(corrected-source,axis=2).max(1)
            interleave.append(dict(start=a,active_pairs=initial,peak_mm=drift.max(),
                                   altered_frames=(a+np.flatnonzero(drift>1.e-9))))
            source[:]=corrected
    expected['Body'][:]=local['Body']
    for f in range(n):
        local['Body'][f]=rig.local('Body',matrices[f],local['Body'][f])
    inventory=install(rig,matrices,local,score,folder)
    del local
    checks=reopen(folder,trial,expected,clock)
    np.savez_compressed(folder/'mesh.npz',**{k+'_'+tag:v for k,(x,t) in trial.parts.items()
            for tag,v in [('tri',t.astype('i')),('bind',x),('uv',trial.uv[k]),('weights',rig.weights[k])]},
            matrices=matrices,score=score)
    dump(folder/'playback.json',dict(name=name,actor=actor,joints=JOINTS,parents=PARENTS,pivots_mm=rig.pivots,
            eyes=trial.model.eyes,landmarks=trial.landmarks,sites=trial.site,seams={k:len(i) for k,(i,j) in trial.seams.items()},
            registration=getattr(trial.model,'registration',None),parts=inventory,
            frames=checks,correction=summary,temporal=interleave,raw_sentinels=raw_checks))
    print(folder.name,'reloaded',len(checks),'peak mm',max(c['blender']['peak_mm'] for c in checks),
          'keys',{k:len(v['keys']) for k,v in inventory.items()},flush=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate",choices=CANDIDATES)
    parser.add_argument("actor",choices=ACTORS)
    parser.add_argument("--probe",action='store_true',help='Only the 16 sentinel poses, under probe/')
    args=parser.parse_args()
    build(args.candidate,args.actor,args.probe)

